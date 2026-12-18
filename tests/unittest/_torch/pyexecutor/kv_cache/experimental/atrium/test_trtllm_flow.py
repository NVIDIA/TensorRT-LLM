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
"""atrium's TensorRT-LLM adapter (rank agent) and directory service against the real atrium core, without a GPU: the
directory service in process, every rank's pool logic (``AtriumRank``) over a fake KV cache manager whose pages carry
token-derived patterns.

Each scenario checks, after every step:
- every page a request reads after a landing holds the pattern of its own tokens (no stale, misplaced or shifted page);
- the directory's view equals the engine's: the FA pages atrium holds on each GPU are exactly the slots of the
  directory's copies there, snapshots likewise, host slots in use are exactly the host copies' (no leak, no early free);
- every copy the directory knows holds the bytes of its blocks;
- the core's own invariants (``Directory.check``).

CPU only (numpy, msgpack): imports neither TensorRT-LLM nor torch.
"""

import collections
import os
import random
import sys
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.rank import AtriumRank, RankConfig  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import HostDaemon  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.client import LoopbackHub  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.hostslots import ExtentAllocator  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService  # noqa: E402
from fake_kvcm import FA, PAGE_BYTES, TPB, WIN, FakeBackend, FakeHostdAgent, FakeHostdArena, FakeKvcm, World, \
    pattern, POOLS  # noqa: E402
import priors  # noqa: E402  (the workload's priors of a feature a scenario turns on: tests/priors.py)

REWIND = 8  # tokens: window blocks = ceil((8 - 1 + 8) / 4) = 4, as the core's ceil((8 + 8) / 4)


class Deployment:
    def __init__(self, ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots=None, arena_slots=None, checksum=1,
                 delay=1, watermarks=None, free_report_s=1.0, nic=True, host_moves=True, gen_arena_slots=None,
                 gen_host_path="nic", gen_pool=False, ctx_pool=False, sets=None, unified=False, clock=None,
                 gen="auto", hostd_nodes=0, hostd_bytes=8192, token=None, one_gpu_processes=False, caps=None, svc=None,
                 rank_setup=None, hostd_hosts=()):
        """``caps``: {role: caps.Capabilities} the workers of that role read of their server (None: not read, as a
        rank built without the engine). ``hostd_nodes``: generation nodes after the others whose GPU processes run without atrium, each with a host
        daemon per NUMA node (two, on rails 2n and 2n + 1) lending ``hostd_bytes`` of host memory; ``hostd_hosts``:
        hosts of ranks ("node1") that run such daemons too, their ranks with no host arena of their own. ``token``: the
        deployment token of the service and every worker. ``one_gpu_processes``: every process sees only its own GPU,
        as CUDA device 0 (CUDA_VISIBLE_DEVICES = that GPU: a DWDP context node's single-GPU servers); its physical GPU
        on the node is ``gpu``. ``svc``: more AtriumService keywords (the in-flight dedupe's values). ``rank_setup``:
        called with each rank before its hello (an engine seam it attaches to, e.g. prefix streaming's)."""
        gpu_slots = gpu_slots or {FA: 400, WIN: 200}
        arena_slots = arena_slots or {FA: 400, WIN: 120}
        self.world = World()
        ranks = []
        for n in range(ctx_nodes + gen_nodes):
            role = "ctx" if n < ctx_nodes else "gen"
            for d in range(per_node):
                ranks.append((role, f"node{n}", d))
        hostds = [(f"node{ctx_nodes + gen_nodes + i}", numa) for i in range(hostd_nodes) for numa in (0, 1)]
        hostds += [(host, numa) for host in hostd_hosts for numa in (0, 1)]
        # (TRTLLM_ATRIUM_EXPORT_EPOCH=1: the ranks export with an epoch and check their reads; the service grants)
        epoch = {"validate_export_epoch": os.environ.get("TRTLLM_ATRIUM_EXPORT_EPOCH") == "1"}
        self.svc = AtriumService(len(ranks) + len(hostds), rewind_tokens=REWIND, watermarks=watermarks,
                                 host_moves=host_moves, gen_pool=gen_pool, ctx_pool=ctx_pool, sets=sets, gen=gen,
                                 token=token, **{**epoch, **(svc or {})})
        self.svc.excluded_wait_s = 0.0  # (time-bounded; scenarios that need it switch it on)
        self.hub = LoopbackHub(self.svc, clock=clock)  # (clock: the fake_clock fixture's)
        self.ranks = {}
        for role, host, d in ranks:
            name = f"{role}-{host}-{d}"
            kv = FakeKvcm(self.world, name, gpu_slots)
            ar = gen_arena_slots if role == "gen" and gen_arena_slots is not None else arena_slots
            ar = None if host in hostd_hosts else ar  # (a host daemon's node holds no process's arena)
            be = FakeBackend(kv, REWIND, ar, delay=delay, nic=nic, unified=unified)
            dev = 0 if one_gpu_processes else d
            r = AtriumRank(be, self.hub.channel(name), RankConfig(role, name, host, dev, checksum=checksum,
                                                                    release_slice=3, log_s=1e9,
                                                                    free_report_s=free_report_s,
                                                                    gen_host_path=gen_host_path, token=token,
                                                                    caps=(caps or {}).get(role),
                                                                    **({"gpu": d} if one_gpu_processes else {})))
            r.snap_reserve_target = 2
            r.land_poll_s = 0.0  # (the queued landings are looked at on every pump)
            r.chunk_tokens = 3 * TPB  # (ctx_request's chunk)
            r.ctx_claim_reserve_tokens = 2 * r.chunk_tokens  # (two chunks: 16,384 tokens for 8,192-token chunks)
            r.ctx_starve_s = 0.0  # (time-based: the scenarios that need the starvation guard switch it on)
            self.ranks[name] = r
        self.hostds = {}
        for host, numa in hostds:
            name = f"hostd-{host}-{numa}"
            self.hostds[name] = HostDaemon(name, host, numa, FakeHostdArena(self.world, name, hostd_bytes),
                                           [(2 * numa + k, FakeHostdAgent(name, 2 * numa + k)) for k in (0, 1)],
                                           self.hub.channel(name), clock=self.hub.clock,
                                           health=lambda: {"numa_free": 1 << 40, "rss": 1 << 30}, token=token)
        self.stalled = set()  # host daemons a scenario does not pump (a stalled process)
        for r in self.ranks.values():
            if rank_setup is not None:
                rank_setup(r)
            r.hello()
        for h in self.hostds.values():
            h.hello()
        self.pump()
        assert all(r.ready for r in self.ranks.values()) and all(h.ready for h in self.hostds.values())
        self.tokens_of_key = {}
        self.expect_claim_bad = False
        self.flips = ()  # FA bytes a test perturbed (XOR values; a recomputation's other last bits)
        self.rid = 0
        self.verified_pages = 0

    def ctx(self, i):
        return [r for r in self.ranks.values() if r.role == "ctx"][i]

    def gen(self, i):
        return [r for r in self.ranks.values() if r.role == "gen"][i]

    def pump(self, rounds=200):
        """Until no rank has work in flight or a message it has not handled: in its inbox, or held back in its
        backlog by a wait for a peer's export (a PEER round trip, e.g. the NIC warm-up's at a wall-clock moment)."""
        for _ in range(rounds):
            for r in self.ranks.values():
                r.pump(0)
            for name, h in self.hostds.items():
                if name not in self.stalled:
                    h.pump(0)
            if not any(r.busy() or r.ch.inbox or r._backlog for r in self.ranks.values()) and not any(
                    h.ch.inbox for name, h in self.hostds.items() if name not in self.stalled):
                break
        for r in self.ranks.values():
            assert r.counters["pump_error"] == 0, r.counters
            assert r.counters["checksum_bad"] == 0, r.counters
        bad = {k: v for k, v in self.svc.counters.items()
               if v and (k.endswith("without_slots") or k in ("handler_error", "load_from_gen_refused")
                         or (k == "claim_dg_bad" and not self.expect_claim_bad))}
        assert not bad, bad

    # ------------------------------------------------------------------------------------------- one request
    def remember(self, tokens):
        k = (len(tokens) - 1) // TPB
        blob = P.chain_keys(tokens, TPB, k)
        for i, key in enumerate(P.key_list(blob)):
            self.tokens_of_key[key] = (tokens, i)

    def ctx_request(self, rank, tokens, chunk=12, expect_gen=False, ref=None):
        self.rid += 1
        rid, ref = self.rid, (ref or f"r{self.rid}")
        tokens = np.asarray(tokens, np.int64)
        self.remember(tokens)
        Pn = len(tokens)
        rank.exec_admit(rid, ref, tokens, Pn, None, None, expect_gen)
        for _ in range(100):
            if not rank.exec_pending([rid]):
                break
            self.pump(5)
        assert not rank.exec_pending([rid])
        kv = rank.be.k
        c = kv.new_cache(tokens, Pn - 1)
        m = len(c.fa)
        self.verify_cache(kv, c, tokens, m)
        pos = m * TPB
        while pos < Pn:
            end = min(Pn, pos + chunk)
            kv.grow(c, -(-end // TPB))
            kv.write_pattern(c, pos // TPB, -(-end // TPB))
            rank.exec_chunk(rid, c, end, end == Pn)
            kv.commit(c, end)
            pos = end
        rank.exec_prefill_end(rid, c)
        rank.exec_last_use(c)  # (the connector's after_prefill: a no-op unless release_at_last_use)
        self.pump()
        return rid, ref, c, m

    def ctx_free(self, rank, rid, c):
        if not rank.exec_adopt(rid, c):
            rank.be.k.close(c)
        else:
            c.detached = True  # (TensorRT-LLM right after take_over: _detach_index_slot)
        self.pump()

    def handoff(self, rank_ctx, c, gen_rank, ref, tokens):
        """The transceiver: the gen allocates the prompt and receives FA + the live window from the ctx's pages."""
        self.rid += 1
        rid = self.rid
        kv = gen_rank.be.k
        Pn = len(tokens)
        g = kv.new_cache(np.asarray(tokens, np.int64), None)
        kv.grow(g, -(-Pn // TPB), history=Pn)
        src, dst = ("gpu", rank_ctx.be.k.name), ("gpu", kv.name)
        for j in range(len(g.fa)):
            for lg, a, b in ((FA, c.fa, g.fa), (WIN, c.win, g.win)):
                if b[j] >= 0:
                    assert a[j] >= 0, "the ctx lost a page the gen needs"
                    for p in range(POOLS[lg]):
                        self.world.mem[dst][lg][p][b[j]] = self.world.mem[src][lg][p][a[j]]
        gen_rank.exec_received(rid, ref, g, Pn, np.asarray(tokens, np.int64), None)
        self.pump()
        return rid, g

    def gen_end(self, gen_rank, rid, g, extra_blocks=2):
        kv = gen_rank.be.k
        kv.grow(g, len(g.fa) + extra_blocks)
        if not gen_rank.exec_adopt(rid, g):
            kv.close(g)
        else:
            g.detached = True  # (TensorRT-LLM right after take_over: _detach_index_slot)
        self.pump()

    # ------------------------------------------------------------------------------------------- checks
    def verify_cache(self, kv, c, tokens, m):
        mem = self.world.mem[("gpu", kv.name)]
        for j in range(m):
            for lg, lst in ((FA, c.fa), (WIN, c.win)):
                s = lst[j]
                if s < 0:
                    continue
                for p in range(POOLS[lg]):
                    assert self.same(mem[lg][p][s], pattern(tokens, j, lg, p), lg), \
                        f"{kv.name}: block {j} lg {lg} pool {p} slot {s} holds wrong bytes"
                    self.verified_pages += 1

    def same(self, got, want, lg):
        if np.array_equal(got, want):
            return True
        return lg == FA and any(np.array_equal(got, want ^ f) for f in self.flips)

    def check(self):
        core = self.svc.core
        core.check()
        by_loc = {p.loc_id: p for p in self.svc.parts.values()}
        fa_at = collections.defaultdict(set)
        snap_at = collections.defaultdict(set)
        host_fa, host_win = set(), set()
        for run in set(core.index.values()):
            for c in run.ext:
                if c.slots is None:
                    # a running request's working copy before its prefill report: not readable by anyone
                    assert c.pins > 0 and not c.leases and not c.moving, f"copy {c} without slots"
                    continue
                for i, s in enumerate(c.slots):
                    pos = c.a + i
                    if s < 0:
                        # a running request's working copy before its prefill report: not readable by anyone
                        assert c.pins > 0 and not c.leases and not c.moving, f"unreported slot in {c}"
                        continue
                    key = run.keys[pos - run.pos0]
                    tokens, ki = self.tokens_of_key[key]
                    assert ki == pos
                    if c.loc.loc.kind == "host":
                        host_fa.add(s)
                        ar, sl = P.split_global_slot(s)
                        store = ("host", self.svc.arenas[int(ar)].owner.name)
                    else:
                        fa_at[c.loc.loc.id].add(s)
                        store, sl = ("gpu", by_loc[c.loc.loc.id].name), s
                    if c.moving == 0:
                        got = self.world.mem[store][FA][0][int(sl)]
                        assert self.same(got, pattern(tokens, pos, FA, 0), FA), f"copy {c} block {pos} wrong bytes"
            for q, sn in run.snaps.items():
                assert sn.slots is not None
                lo = q - len(sn.slots)
                key = run.keys[q - 1 - run.pos0]
                tokens, ki = self.tokens_of_key[key]
                for i, s in enumerate(sn.slots):
                    if sn.loc.loc.kind == "host":
                        host_win.add(s)
                        ar, sl = P.split_global_slot(s)
                        store = ("host", self.svc.arenas[int(ar)].owner.name)
                    else:
                        snap_at[sn.loc.loc.id].add(s)
                        store, sl = ("gpu", by_loc[sn.loc.loc.id].name), s
                    for p in range(POOLS[WIN]):
                        assert np.array_equal(self.world.mem[store][WIN][p][int(sl)],
                                              pattern(tokens, lo + i, WIN, p)), f"snapshot {sn} block {lo + i} wrong"
        for r in self.ranks.values():
            if self.svc.parts[r.cfg.name].lost:
                continue  # (a dead process: the directory keeps nothing of it)
            held = set()
            for h in r._holds.values():
                held |= {int(s) for s, k in zip(h.fa, h.kept) if k}
            held |= set(r._fa_lent)  # units pulled into this GPU (ctx VRAM pool)
            # held pages are all tracked; tracked pages are held, or still a running request's own pages
            pending = set(r._pending_slots)
            assert held <= fa_at[r.loc], (r.cfg.name, "held, untracked", sorted(held - fa_at[r.loc])[:10])
            assert fa_at[r.loc] <= held | pending, (r.cfg.name, "tracked, not held",
                                                    sorted(fa_at[r.loc] - held - pending)[:10])
            assert set(r._win_tags) == snap_at[r.loc], (r.cfg.name, sorted(set(r._win_tags) ^ snap_at[r.loc])[:10])
        # host slots in use = host copies (+ destinations of moves in flight)
        inflight_fa, inflight_win = set(), set()
        for mv, dst, _ in (*self.svc.moves.values(), *self.svc.hung_moves.values()):  # (hung: until they end)
            (inflight_fa if mv.kind == "fa" else inflight_win).update(int(x) for x in dst)
        for ar in self.svc.arenas:
            if ar.owner.lost:
                continue
            spans = []
            for lg, used in ((FA, host_fa | inflight_fa), (WIN, host_win | inflight_win)):
                mine = {int(s) & P.ARENA_MASK for s in used if (int(s) >> P.ARENA_SHIFT) == ar.idx}
                al = ar.alloc[lg]
                if ar.chunks is None:
                    assert al.free + len(mine) == al.num_slots, (ar.idx, lg, al.free, len(mine))
                else:
                    # unified: the allocator's live slots are exactly the directory's, and no two share a byte
                    ca, per = ar.chunks, ar.chunks.per[lg]
                    live = {s for c in range(ca.n_chunks) if ca.owner[c] == lg
                            for s in range(c * per, (c + 1) * per) if s not in set(ca.part[lg].get(c, ()))}
                    assert live == mine, (ar.idx, lg, sorted(live ^ mine)[:8])
                    spans += [(s * PAGE_BYTES[lg], (s + 1) * PAGE_BYTES[lg]) for s in mine]
            spans.sort()
            for (a0, b0), (a1, b1) in zip(spans, spans[1:]):
                assert b0 <= a1, ("host blocks share bytes", ar.idx, (a0, b0), (a1, b1))


def toks(seed, n):
    return list(np.random.default_rng(seed).integers(1, 50, n))


# ----------------------------------------------------------------------------------------------- unit pieces
def test_chain_keys_prefix_and_salt():
    t = np.random.default_rng(0).integers(0, 1000, 400)
    a = P.key_list(P.chain_keys(t, 4, 100))
    assert a[:30] == P.key_list(P.chain_keys(t[:123], 4, 30))
    t2 = t.copy()
    t2[50] += 1
    b = P.key_list(P.chain_keys(t2, 4, 100))
    assert a[:12] == b[:12] and all(x != y for x, y in zip(a[12:], b[12:]))
    assert all(x != y for x, y in zip(a, P.key_list(P.chain_keys(t, 4, 100, salt=b"s"))))
    assert len(set(a)) == 100


def test_extent_allocator():
    al = ExtentAllocator(20)
    x = al.alloc(5)
    assert list(x) == [19, 18, 17, 16, 15]
    y = al.alloc(15)
    assert al.alloc(1) is None and al.free == 0
    al.release(x)
    al.release(y[:3])
    assert al.free == 8
    with pytest.raises(ValueError):
        al.release(x[:1])
    z = al.alloc(8)
    assert sorted(z.tolist()) == sorted(x.tolist() + y[:3].tolist())


# ----------------------------------------------------------------------------------------------- flows
def test_ctx_only_pull_from_peer_rank():
    """A request on ctx rank 0, then one sharing its prefix on rank 1 pulls it (no recompute)."""
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=2)
    r0, r1 = d.ctx(0), d.ctx(1)
    base = toks(1, 61)
    rid, ref, c, m = d.ctx_request(r0, base)
    assert m == 0
    d.ctx_free(r0, rid, c)
    d.check()
    second = base + toks(2, 23)
    rid2, ref2, c2, m2 = d.ctx_request(r1, second)
    assert m2 == (len(base) - 1) // TPB, "the second request must resume at the first one's end"
    assert r1.counters["ready_hit"] == 1 and r1.counters["landed_blocks"] == m2
    assert r1.counters["checksum_fa_blocks"] > 0 and r1.counters["checksum_snap_blocks"] > 0
    d.ctx_free(r1, rid2, c2)
    d.check()
    # a third request on rank 0 resumes at the second one's end, pulling the new part from rank 1 and the older
    # part from its own held pages
    third = second + toks(3, 9)
    rid3, _, c3, m3 = d.ctx_request(r0, third)
    assert m3 == (len(second) - 1) // TPB
    d.ctx_free(r0, rid3, c3)
    d.check()
    assert d.verified_pages > 0


def test_a_landing_runs_on_its_own_stream():
    """With a stream per landing (KvcmBackend TRTLLM_ATRIUM_LAND_STREAMS), every copy of a landing and its events
    (slots ready, landed) go on that stream: nothing queued for another landing or a move comes in between."""
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=2)
    r0, r1 = d.ctx(0), d.ctx(1)
    base = toks(1, 61)
    rid, _, c, _ = d.ctx_request(r0, base)
    d.ctx_free(r0, rid, c)
    r1.be.own_streams = True
    r1.be.stream_log.clear()
    rid2, _, c2, m2 = d.ctx_request(r1, base + toks(2, 23))
    assert m2 == (len(base) - 1) // TPB and r1.counters["ready_hit"] == 1
    land = [x for x in r1.be.stream_log if x[1] == "land1"]
    assert ("copy", "land1") in land and sum(1 for x in land if x[0] == "record") >= 2  # slots ready, landed
    # the reserve snapshot set was borrowed on another stream: the executor's copy into it waits for the borrow
    assert ("wait", "exec") in r1.be.stream_log and not r1._set_ev.get(-1)
    d.ctx_free(r1, rid2, c2)
    d.check()


def test_stream_pool_and_ring():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.backend import StreamPool, StreamRing

    class S:
        n = 0

        def __init__(self):
            S.n += 1
            self.cuda_stream = 100 + S.n

    pool = StreamPool(S, 2)
    a, b = pool.take(), pool.take()
    assert a != b and pool.take() is None and pool.refused == 1
    pool.give(a)
    assert pool.take() == a and pool.made == 2
    ring = StreamRing(S, 3, 0.25)
    got = [ring.current(t) for t in (0.0, 0.1, 0.3, 0.6, 0.8)]
    assert got[0] == got[1] and len({got[0], got[2], got[3]}) == 3 and got[4] == got[0]


def test_rewind_resume():
    """A continuation that leaves the chain inside the rewind tail still resumes (window landed from the tail)."""
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=2)
    r0, r1 = d.ctx(0), d.ctx(1)
    base = toks(5, 81)
    rid, _, c, _ = d.ctx_request(r0, base)
    d.ctx_free(r0, rid, c)
    k = (len(base) - 1) // TPB
    fork = base[: (k - 1) * TPB + 1] + toks(6, 20)  # diverges one block before the end
    rid2, _, c2, m2 = d.ctx_request(r1, fork)
    assert m2 == k - 1
    d.ctx_free(r1, rid2, c2)
    d.check()
    assert r1.counters["snap_incomplete"] == 0 and r1.counters["snap_sent"] == 1
    # the same prompt again on the first rank: a full resume, the snapshot taken from the landed tail (on the
    # landing's own stream, after the set's borrow)
    r0.be.own_streams = True
    r0.be.stream_log.clear()
    rid3, _, c3, m3 = d.ctx_request(r0, base)
    lg = r0.be.stream_log
    if r0.counters["snap_copy_landed_blocks"]:
        w = [i for i, x in enumerate(lg) if x[0] == "wait" and str(x[1]).startswith("land")]
        assert w and w[0] < max(i for i, x in enumerate(lg) if x[0] == "copy" and str(x[1]).startswith("land"))
    assert m3 == k
    d.ctx_free(r0, rid3, c3)
    d.check()
    assert r0.counters["snap_incomplete"] == 0


def test_multi_turn_ctx_gen_host():
    """Turns alternate ctx ranks; each turn's prefix comes back from the gen node's host."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    conv = toks(10, 41)
    g = d.gen(0)
    prev_k = 0
    for turn in range(5):
        rc = d.ctx(turn % 2)
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        assert m == prev_k, (turn, m, prev_k)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.check()
        d.gen_end(g, grid, gc)
        d.check()
        prev_k = (len(conv) - 1) // TPB
        conv = conv + toks(100 + turn, 7) + toks(200 + turn, 11)  # assistant text + next user message
    host_path = sum(v for r in (d.ctx(0), d.ctx(1)) for k, v in r.counters.items() if k == "load_bytes_nic_host_gen")
    assert host_path > 0, "the gen node's host is read over the NIC"
    assert d.world.fabric_gen_host == 0, "no copy engine touched the gen node's host from another node"
    assert g.counters["moves_spill"] >= 4
    assert not g._holds, "the gen keeps nothing after its spills landed"


def test_spill_goes_through_the_copy_pacer():
    """A decode end's spill to the gen node's host is one copy pacer job (KvcmBackend.copy_out); its DONE waits
    for the job, and the next turn reads the prefix back from that host."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    conv = toks(10, 41)
    g = d.gen(0)
    rc = d.ctx(0)
    rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
    grid, gc = d.handoff(rc, c, g, ref, conv)
    d.ctx_free(rc, rid, c)
    d.gen_end(g, grid, gc)
    d.check()
    assert g.counters["moves_spill"] >= 1
    assert ("paced", None) in g.be.stream_log and g.be.paced_jobs
    assert all(j.left == 0 for j in g.be.paced_jobs), "every paced job was polled to completion before its DONE"
    assert not g._holds and g.counters["paced_copy_failed"] == 0
    conv2 = conv + toks(100, 7) + toks(200, 11)
    rc2 = d.ctx(1)
    rid2, _, c2, m2 = d.ctx_request(rc2, conv2, expect_gen=True)
    assert m2 == (len(conv) - 1) // TPB, "the spilled prefix comes back"
    d.ctx_free(rc2, rid2, c2)
    d.check()


def test_failed_paced_spill_is_given_up():
    """A copy pacer job that fails reports its move not done (DONE ok False): the source stays the main copy,
    the directory stays consistent, and nothing is read from the destination."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    conv = toks(10, 41)
    g = d.gen(0)
    g.be.fail_paced = "RuntimeError('cudaMemcpyBatchAsync failed')"
    rc = d.ctx(0)
    rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
    grid, gc = d.handoff(rc, c, g, ref, conv)
    d.ctx_free(rc, rid, c)
    d.gen_end(g, grid, gc)
    d.check()
    assert g.counters["paced_copy_failed"] >= 1 and g.counters["nic_move_failed"] == 0
    g.be.fail_paced = None
    conv2 = conv + toks(100, 7) + toks(200, 11)
    rc2 = d.ctx(1)
    rid2, _, c2, m2 = d.ctx_request(rc2, conv2, expect_gen=True)
    d.ctx_free(rc2, rid2, c2)
    d.check()


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_random_world_under_pressure(seed):
    """Many conversations, forks, random interleavings, small memories (demotions, drops)."""
    rng = random.Random(seed)
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 160, WIN: 120},
                   arena_slots={FA: 90, WIN: 40}, delay=rng.choice([0, 1, 3]))
    convs = [toks(1000 * seed + i, rng.randint(9, 40)) for i in range(6)]
    for step in range(40):
        i = rng.randrange(len(convs))
        conv = convs[i]
        rc = d.ctx(rng.randrange(2))
        g = d.gen(rng.randrange(2))
        rid, ref, c, m = d.ctx_request(rc, conv, chunk=rng.choice([4, 8, 13, 100]), expect_gen=True)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        if rng.random() < 0.5:
            d.ctx_free(rc, rid, c)
            d.gen_end(g, grid, gc)
        else:
            d.gen_end(g, grid, gc)
            d.ctx_free(rc, rid, c)
        for _ in range(rng.randint(0, 3)):
            d.hub.tick()
            d.pump()
        d.check()
        if rng.random() < 0.2:  # a fork of this conversation
            cut = rng.randint(1, max(1, len(conv) - 1))
            convs.append(conv[:cut] + toks(rng.randrange(10**6), rng.randint(3, 12)))
        convs[i] = conv + toks(rng.randrange(10**6), rng.randint(1, 15))
        if len(convs[i]) > 120:
            convs[i] = toks(rng.randrange(10**6), 10)
    hits = sum(r.counters["ready_hit"] for r in d.ranks.values())
    assert hits > 0
    assert d.verified_pages > 0


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_concurrent_requests_tight_memory(seed):
    """Several requests in flight at once on every rank, memories small enough that the directory demotes ctx
    snapshots and at-rest chains to hosts and drops the lowest-value units; free bytes reported on every pump."""
    rng = random.Random(100 + seed)
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 140, WIN: 70},
                   arena_slots={FA: 50, WIN: 24}, delay=rng.choice([0, 2]), free_report_s=0.0,
                   watermarks={"ctx": (0.25, 0.35), "gen": (0.15, 0.25), "none": (0.05, 0.1)})
    convs = [toks(7000 * seed + i, rng.randint(9, 50)) for i in range(10)]
    live = []  # (stage, data)
    done = 0
    for step in range(160):
        if len(live) < 4 and rng.random() < 0.6:
            i = rng.randrange(len(convs))
            if any(x[1]["i"] == i for x in live):
                continue
            conv = convs[i]
            rc = d.ctx(rng.randrange(2))
            try:
                rid, ref, c, m = d.ctx_request(rc, conv, chunk=rng.choice([4, 8, 100]), expect_gen=True)
            except MemoryError:
                d.hub.tick()
                d.pump()
                continue
            live.append(["ctx", {"i": i, "rc": rc, "rid": rid, "ref": ref, "c": c, "conv": conv}])
        elif live:
            j = rng.randrange(len(live))
            stage, x = live[j]
            try:
                if stage == "ctx":
                    g = d.gen(rng.randrange(2))
                    x["g"] = g
                    x["grid"], x["gc"] = d.handoff(x["rc"], x["c"], g, x["ref"], x["conv"])
                    live[j][0] = "both"
                elif stage == "both":
                    if rng.random() < 0.5:
                        d.ctx_free(x["rc"], x["rid"], x["c"])
                        live[j][0] = "gen"
                    else:
                        d.gen_end(x["g"], x["grid"], x["gc"])
                        live[j][0] = "ctxonly"
                elif stage == "gen":
                    d.gen_end(x["g"], x["grid"], x["gc"])
                    live.pop(j)
                    done += 1
                elif stage == "ctxonly":
                    d.ctx_free(x["rc"], x["rid"], x["c"])
                    live.pop(j)
                    done += 1
            except MemoryError:
                pass
            if stage in ("gen", "ctxonly"):
                i = x["i"]
                convs[i] = x["conv"] + toks(rng.randrange(10**6), rng.randint(2, 20))
                if len(convs[i]) > 150:
                    convs[i] = toks(rng.randrange(10**6), 12)
        d.hub.tick()
        d.pump()
        d.check()
    assert done > 10
    svc = d.svc.counters
    moved = svc["move_demote_done"] + svc["move_spill_done"]
    assert moved > 0
    dropped = sum(v for k, v in d.svc.core.counters.items() if k.startswith("drop_capacity"))
    assert dropped > 0 or svc["move_demote_done"] > 0


def test_scheduler_gate_hides_landing_requests(monkeypatch):
    """AtriumHooks.filter_schedulable (the scheduler's hook): an unseen first chunk is admitted and hidden until its
    lookup is answered (a miss is schedulable in the same pass after the bounded wait), a hit stays hidden until its
    prefix landed; other requests pass."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector as hooks

    monkeypatch.setattr(hooks, "_scope", lambda kvcm, req: None)
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=2)
    r0, r1 = d.ctx(0), d.ctx(1)
    base = toks(77, 61)
    rid, _, c, _ = d.ctx_request(r0, base)
    d.ctx_free(r0, rid, c)

    class Req:
        def __init__(self, rid, tokens, state=0, first=True):
            self.py_request_id, self.state_value, self.is_first_context_chunk = rid, state, first
            self.tokens = np.asarray(tokens, np.int32)
            self.prompt_len = len(tokens)
            self.lora_task_id = None
            self.cache_salt = None
            self.py_disaggregated_params = None
            self.is_context_only_request = False

        def get_tokens_view(self, beam):
            return self.tokens

    class Sched:
        class kv_cache_manager:
            kv_cache_map = {}

    H = hooks.AtriumHooks(r1, executor=None)

    def gate(rank, sched, reqs, state):
        assert rank is r1
        return H.filter_schedulable(reqs, kv_cache_manager=sched.kv_cache_manager, context_init_state=state, wait=True)

    hit = Req(9001, base + toks(78, 9))
    miss = Req(9002, toks(79, 30))
    running = Req(9003, toks(80, 30), state=5)
    reqs = [hit, miss, running]
    out = gate(r1, Sched, reqs, 0)
    assert out == [running]  # both lookups unanswered, no wait
    d.pump()
    out = gate(r1, Sched, reqs, 0)
    assert miss in out and running in out
    for _ in range(20):
        if hit in gate(r1, Sched, reqs, 0):
            break
        d.pump(1)
    assert hit in gate(r1, Sched, reqs, 0)
    assert r1.counters["ready_hit"] == 1 and r1.counters["ready_miss"] == 1


def test_unanswered_lookup_times_out_to_a_miss():
    """A lookup the service never answers (service gone) stops holding the request after admit_timeout_s; a late
    answer is refused (its lease released)."""
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=2)
    r0 = d.ctx(0)
    r0.admit_timeout_s = 0.0
    saved = r0.ch.send
    r0.ch.send = lambda m: None  # the service never hears it
    r0.exec_admit(5001, "lost", np.asarray(toks(91, 50), np.int32), 50, None, None, False)
    r0.pump(0)
    assert not r0.exec_pending([5001])
    assert r0.counters["admit_timeout"] == 1
    r0.ch.send = saved


def _host_world(**kw):
    """2 ctx nodes + 1 gen node, one rank each; the gen node's host holds 12 FA blocks, the ctx hosts plenty."""
    return Deployment(ctx_nodes=2, gen_nodes=1, per_node=1, gen_arena_slots={FA: 12, WIN: 8},
                      arena_slots={FA: 300, WIN: 60}, **kw)


def _fill_gen_host(d, n_convs=6):
    """Conversations served ctx -> gen; each decode end spills its prompt to the (small) gen host."""
    g = d.gen(0)
    convs = [toks(500 + i, 23) for i in range(n_convs)]
    for i, conv in enumerate(convs):
        rc = d.ctx(i % 2)
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(g, grid, gc)
        d.hub.tick()
        d.pump()
        d.check()
    return convs


def test_full_host_moves_to_host_with_room():
    """A full host (the gen node's) makes room by moving units to another node's host over the NIC, not by
    dropping them; the moved chains still serve follow-up turns."""
    d = _host_world()
    convs = _fill_gen_host(d)
    svc, core = d.svc.counters, d.svc.core.counters
    assert d.svc.host_moves_on
    assert svc["move_host_read_sent"] + svc["move_host_write_sent"] > 0, dict(svc)
    assert svc["move_demote_done"] > 0
    dropped = sum(v for k, v in core.items() if k.startswith("drop_capacity"))
    assert dropped == 0, dict(core)
    assert d.world.nic_bytes["read"] + d.world.nic_bytes["write"] > 0
    assert d.world.fabric_gen_host == 0
    # the stats name each move's direction by node role and every location's pools (cap, used, secondary, external)
    moved = {k: v for k, v in svc.items() if k.startswith("move_host_fa_bytes_")}
    assert moved.get("move_host_fa_bytes_gen_to_ctx", 0) > 0, moved
    pools = d.svc.stats()["pools"]
    hosts = {name: p for name, p in pools.items() if name.startswith("host")}
    assert len(hosts) == 3 and all(p["outgoing"] >= 0 for p in hosts.values())
    assert all(0 <= v[1] <= v[0] for p in hosts.values() for k, v in p.items() if k != "outgoing")
    # every conversation resumes at its end, from wherever its blocks are now
    for i, conv in enumerate(convs):
        rc = d.ctx((i + 1) % 2)
        nxt = conv + toks(900 + i, 5)
        rid, ref, c, m = d.ctx_request(rc, nxt)
        assert m == (len(conv) - 1) // TPB, (i, m)
        d.ctx_free(rc, rid, c)
        d.check()


def test_moves_a_peer_never_reports_stop_counting_as_free(fake_clock):
    """A peer that never reports the moves it ran (its DONE never comes): they stay open, and past move_stale_s their
    bytes no longer count as free room at their sources (the core's move_stale); the service's stats name them."""
    d = _host_world(clock=fake_clock)
    for r in d.ranks.values():
        send = r.ch.send
        r.ch.send = lambda m, send=send: None if m.get("t") == P.DONE and int(m.get("id", -1)) >= 0 else send(m)
    _fill_gen_host(d)
    core = d.svc.core
    open_ = [mv for mv in core.moves.values()]
    assert open_ and d.svc.stats()["moves_stale"] == 0
    out = {st.loc.name: st.outgoing for st in core.states if st.outgoing}
    assert out and not core.counters["move_stale"]
    for _ in range(int(core.pc.move_stale_s // 10) + 1):  # (in steps: the ranks and the service keep talking)
        fake_clock.advance(10.0)
        d.hub.tick()
        d.pump()
    assert core.counters["move_stale"] == len(open_) and d.svc.stats()["moves_stale"] == len(open_)
    assert all(st.outgoing == 0 for st in core.states if st.loc.name in out)


def test_full_host_drops_without_host_moves():
    """The same world without host -> host moves (no NIC): the full host drops (the earlier behaviour)."""
    d = _host_world(nic=False)
    _fill_gen_host(d)
    assert not d.svc.host_moves_on
    dropped = sum(v for k, v in d.svc.core.counters.items() if k.startswith("drop_capacity"))
    assert dropped > 0
    assert d.svc.counters["move_host_read_sent"] == 0


@pytest.mark.parametrize("how", ["start", "config"])
def test_gen_host_over_fabric_when_asked(how):
    """gen_host_path="fabric" (for A/B comparisons; at start or by an operator's config message to the service): the
    ctx reads the gen node's host with its copy engines; switched back to "nic", over the NIC again."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, gen_host_path="fabric" if how == "start" else "nic")
    if how == "config":
        d.hub.deliver(d.svc.handle("operator", {"t": "config", "gen_host_path": "fabric"}, 0.0))
        d.pump()
        assert d.ctx(0).cfg.gen_host_path == "fabric"
    conv = toks(77, 30)
    for turn in range(2):
        rid, ref, c, m = d.ctx_request(d.ctx(0), conv, expect_gen=True)
        grid, gc = d.handoff(d.ctx(0), c, d.gen(0), ref, conv)
        d.ctx_free(d.ctx(0), rid, c)
        d.gen_end(d.gen(0), grid, gc)
        d.check()
        if turn == 0:
            assert m == 0
            conv = conv + toks(78, 4)
        else:
            assert m == 7
    assert d.world.fabric_gen_host > 0 and d.world.nic_bytes["read"] == 0
    d.hub.deliver(d.svc.handle("operator", {"t": "config", "gen_host_path": "nic"}, 0.0))
    d.pump()
    rid, ref, c, m = d.ctx_request(d.ctx(0), conv + toks(79, 4))
    assert m == (len(conv) - 1) // TPB and d.world.nic_bytes["read"] > 0
    d.ctx_free(d.ctx(0), rid, c)
    d.check()


def _two_rank_world():
    """Two ctx ranks; one turn on rank 0 (its chain ends on the gen's host); the follow-up turn's tokens."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    conv = toks(4242, 41)
    rid, ref, c, m = d.ctx_request(d.ctx(0), conv, expect_gen=True)
    grid, gc = d.handoff(d.ctx(0), c, d.gen(0), ref, conv)
    d.ctx_free(d.ctx(0), rid, c)
    d.gen_end(d.gen(0), grid, gc)
    d.check()
    return d, conv + toks(4343, 9)


@pytest.mark.parametrize("path", ["nic", "fabric"])
def test_read_pressure_reads_a_gen_host(path):
    """Operator read-pressure test: a ctx rank reads a gen node's arena into its scratch for a while, then reports."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
    r = d.ctx(0)
    d.hub.deliver(d.svc.handle("operator", {"t": "config", "read_pressure": {"path": path, "seconds": 0.05,
                                                                            "mib": 4}}, 0.0))
    r.pump(0)
    assert r._pressure is not None
    t0 = time.monotonic()
    while r._pressure is not None and time.monotonic() - t0 < 5:
        r.pump(0)
    assert r._pressure is None and r.counters[f"pressure_{path}_bytes"] > 0
    if path == "nic":
        assert d.world.nic_bytes["read"] > 0 and d.world.fabric_gen_host == 0
    else:
        assert d.world.fabric_gen_host > 0


def test_host_alloc_spreads_over_the_nodes_arenas():
    """A spill bigger than any one arena's free slots but not than the node's takes slots from several arenas."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.hostslots import Arena

    svc = AtriumService(1)
    from types import SimpleNamespace

    ars = [Arena(i, SimpleNamespace(lost=False), 0, 1, b"", {FA: 10, WIN: 1}) for i in range(3)]
    for a in ars:
        a.alloc[FA].alloc(6)  # 4 free in each
    svc.arenas, svc.arenas_of_node = ars, {0: ars}
    got = svc._alloc_host(0, FA, 10, prefer=None)
    arena, slot = P.split_global_slot(got)
    assert got.size == 10 and len(set(arena.tolist())) == 3 and svc.counters["host_alloc_split"] == 1
    assert svc._alloc_host(0, FA, 3, prefer=None) is None  # 2 left on the node


def _split_world(**kw):
    """1 ctx node + 1 gen node, two ranks (two host arenas) each: every ctx arena holds 4 FA blocks, fewer than a
    conversation's unit (5+ blocks), the ctx node 8; the gen node's host 2 x 12 blocks."""
    return Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_arena_slots={FA: 12, WIN: 8},
                      arena_slots={FA: 4, WIN: 60}, **kw)


def _fill_gen_host_until(d, cond, n_convs=8):
    g = d.gen(0)
    convs = []
    for i in range(n_convs):
        conv = toks(700 + i, 23)
        rc = d.ctx(i % 2)
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(g, grid, gc)
        d.hub.tick()
        d.pump()
        d.check()
        convs.append(conv)
        if cond():
            break
    return convs


def test_host_move_spreads_over_the_destination_nodes_arenas():
    """A host -> host move bigger than any one destination arena's free slots but not than its node's (once 1,019
    such moves given up in an hour) runs as one NIC read per destination arena, each by that arena's owner; the
    unit lands whole (bytes checked) and serves the next turn."""
    d = _split_world()
    svc = d.svc.counters
    convs = _fill_gen_host_until(d, lambda: svc["move_host_split"] > 0)
    assert svc["move_host_split"] == 1 and svc["move_host_split_parts"] == 2, dict(svc)
    assert svc["move_no_host_slots"] == 0 and svc["move_demote_failed"] == 0, dict(svc)
    assert not d.svc.split_moves and not d.svc.part_of
    core = d.svc.core
    host0 = core.ls[d.svc.host_locs[0]]
    spans = [c for r in set(core.index.values()) for c in r.ext if c.loc is host0 and c.slots is not None]
    arenas = {int(a) for c in spans for a in P.split_global_slot(np.asarray(c.slots, np.int64))[0]}
    assert len(arenas) == 2, arenas  # one copy's blocks in both arenas of the ctx node
    # the conversation moved there resumes at its end, read from both arenas
    moved = [conv for conv in convs
             if any(c.loc is host0 for c in core.index[P.key_list(P.chain_keys(np.asarray(conv, np.int64), TPB,
                                                                                1))[0]].ext)]
    assert moved
    for i, conv in enumerate(moved):
        rc = d.ctx(i % 2)
        rid, ref, c, m = d.ctx_request(rc, conv + toks(950 + i, 5))
        assert m == (len(conv) - 1) // TPB, (i, m)
        d.ctx_free(rc, rid, c)
        d.check()


def test_a_split_host_move_fails_whole_when_one_part_fails():
    """One part's read cannot start: the move fails once its other parts ended; every destination slot goes back and
    the source stays the main copy."""
    d = _split_world()
    r1 = d.ctx(1)
    real = r1.be.nic_transfer

    def broken(op, *a, **k):
        if op == "read":
            raise RuntimeError("injected")
        return real(op, *a, **k)

    r1.be.nic_transfer = broken
    svc = d.svc.counters
    _fill_gen_host_until(d, lambda: svc["move_host_split"] > 0)
    assert svc["move_host_split"] == 1 and svc["move_demote_failed"] >= 1, dict(svc)
    assert not d.svc.split_moves and not d.svc.part_of and not d.svc.moves
    for ar in d.svc.arenas_of_node[0]:
        assert ar.alloc[FA].free == ar.alloc[FA].num_slots  # (check() also: host slots in use = host copies)
    d.check()


def test_engine_metrics_hooks(tmp_path):
    """ATRIUM_METRICS=2: the service and the rank agents record stages, transfers (landings, spills) and devices named
    as the directory names its locations; the export finds them."""
    import sqlite3

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium import metrics
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics import export

    rec = metrics.start(level=2, out_dir=str(tmp_path), start_thread=False)
    try:
        d, nxt = _two_rank_world()
        r1 = d.ctx(1)
        assert r1._mx is rec and d.svc._mx is rec
        rid, ref, c, m = d.ctx_request(r1, nxt, expect_gen=True, ref="turn2")
        grid, gc = d.handoff(r1, c, d.gen(0), ref, nxt)
        d.ctx_free(r1, rid, c)
        d.gen_end(d.gen(0), grid, gc)
        d.check()
        names = {x[0] for x in rec.devs}
        assert {"ctx0.0", "ctx0.1", "gen1.0", "host0", "host1"} <= names, names
    finally:
        metrics.stop()
    export.export(str(tmp_path), write_csv=False, quiet=True)
    db = sqlite3.connect(str(tmp_path / "metrics.sqlite"))
    n = {t: db.execute(f"select count(*) from {t}").fetchone()[0] for t in ("stage", "transfer", "device")}
    assert n["stage"] > 0 and n["transfer"] > 0 and n["device"] >= 1, n
    stages = {r[0] for r in db.execute("select distinct stage from stage")}
    assert stages, stages


def test_a_ctx_rank_warms_its_nic_path_to_every_gen_gpu_once():
    """The first transfer to a new peer sets up its connection (much slower than later reads): a ctx rank
    reads two slots of each generation GPU's pool into a scratch buffer, one per rail, before its first landing, and
    each GPU once."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True)
    for r in (d.ctx(0), d.ctx(1)):
        r._t_warm = 0.0
    for _ in range(20):
        d.pump(rounds=5)
        for r in (d.ctx(0), d.ctx(1)):
            r._t_warm = 0.0  # (no waiting between GPUs here)
    gens = {lc for lc, x in d.ctx(0).locs.items() if x.get("role") == "gen"}
    assert len(gens) == 2
    for r in (d.ctx(0), d.ctx(1)):
        assert r._warmed == gens and r.counters["nic_warm_failed"] == 0
    assert d.world.nic_bytes["warm_read"] == 2 * 2 * 2 * PAGE_BYTES[FA]  # 2 ranks x 2 gen GPUs x 2 FA slots
    assert d.world.nic_bytes["gpu_read"] == 0  # (no landing yet)


def test_a_ctx_rank_does_not_warm_a_gpu_whose_pools_hold_head_slices():
    """An attention-TP member's GPU pools hold head slices (another slot size): no whole-head read of them ever
    runs, so the warm-up marks it done without a read (before: three ValueError warnings per member GPU)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True)
    r = d.ctx(0)
    gens = sorted(lc for lc, x in r.locs.items() if x.get("role") == "gen")
    for lc in gens:  # (a TEP8 member: an eighth of our FA page per slot)
        r._stores[("vram", lc)] = {"owner": f"vram:{lc}", "nic": b"m", "nic2": None,
                                   "vram": {"device": 0, "groups": {str(r.fa_lg): [[0, r.be.page_bytes(r.fa_lg) // 8]]},
                                            "num_slots": {}, "bounds": []}}
    r._warmed.clear()  # (the deployment's start may have warmed one already)
    r._warm_tries.clear()
    r._warm_inflight = None
    before = d.world.nic_bytes["warm_read"]
    for _ in range(4):
        r._t_warm = 0.0
        r._nic_warm(0.0)
    assert r._warmed == set(gens) and r.counters["nic_warm_skipped_layout"] == 2
    assert r.counters["nic_warm_failed"] == 0 and d.world.nic_bytes["warm_read"] == before


def test_gen_vram_pool_reads_gen_hbm_over_the_nic_and_claims_room():
    """gen pool: the prompt FA stays in gen HBM after decode (no spill); the next turn reads it from the gen GPU over
    the NIC; a generation admission claim makes the directory demote / drop what the gen holds at rest."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True)
    g = d.gen(0)
    conv = toks(31, 41)
    prev_k = 0  # (read from the second turn on)
    for turn in range(3):
        rc = d.ctx(turn % 2)
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        if turn:
            assert m == prev_k, (turn, m)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(g, grid, gc)
        d.check()
        prev_k = (len(conv) - 1) // TPB
        conv = conv + toks(300 + turn, 7)
    assert g.counters["moves_spill"] == 0, "no spill at decode end"
    assert d.world.nic_bytes["gpu_read"] > 0 and d.world.fabric_gen_host == 0
    assert sum(r.counters["load_bytes_nic_gpu_gen"] for r in (d.ctx(0), d.ctx(1))) > 0
    held = g._held_blocks
    assert held > 0 and g.reclaimable_pages(1) == held
    # an admission claim for more than is free: the gen's at-rest blocks go (to its host, or dropped)
    free_pages = g.be.free_bytes()[FA] // PAGE_BYTES[FA]
    g.exec_deficit(1, free_pages + 5)
    d.pump()
    d.hub.tick()
    d.pump()
    assert g.counters["claims_sent"] == 1
    assert g._held_blocks < held, (g._held_blocks, held, dict(d.svc.counters))
    d.check()


def test_a_generation_init_stalled_without_a_refusal_claims_room(monkeypatch):
    """Admission liveness: the engine's headroom gate let a generation-init request through, its
    allocation failed, and nothing was claimed (the gate claims only what it refuses) while the gen's held at-rest
    pages filled its pool. A request seen in DISAGG_GENERATION_INIT for gen_init_stall_s claims its prompt bytes
    (doubled per further period, at most what the rank holds at rest); the directory takes held pages away."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.connector import AtriumHooks

    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True)
    g = d.gen(0)
    conv = toks(37, 41)
    for turn in range(3):
        rc = d.ctx(turn % 2)
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(g, grid, gc)
        conv = conv + toks(400 + turn, 7)
    d.check()
    held = g._held_blocks
    assert held > 0 and g.gen_init_stall_s == 0.5
    page = g.be.page_bytes(g.fa_lg)
    # the executor's active requests, as on_rank_states sees them: one bound here without pages, a dummy, a decode
    stuck = SimpleNamespace(py_request_id=77, prompt_len=2 * TPB, is_disagg_generation_init_state=True)
    dummy = SimpleNamespace(py_request_id=78, prompt_len=TPB, is_disagg_generation_init_state=True,
                            is_attention_dp_dummy=True)
    decode = SimpleNamespace(py_request_id=79, prompt_len=TPB, is_generation_in_progress_state=True)
    h = object.__new__(AtriumHooks)
    h.rank, h._steps, h.executor = g, None, SimpleNamespace(active_requests=[stuck, dummy, decode])
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    h.on_rank_states([])
    assert g._init_seen == {77: 1000.0} and g._claim_bytes == 0  # just bound: nothing yet
    clock[0] = 1000.6
    h.on_rank_states([])
    assert g.counters["init_stall_claims"] == 1 and g._claim_bytes == 2 * page
    clock[0] = 1000.7
    h.on_rank_states([])  # one claim per period
    assert g.counters["init_stall_claims"] == 1
    clock[0] = 1001.2
    h.on_rank_states([])  # still waiting a period later: twice as much
    assert g.counters["init_stall_claims"] == 2 and g._claim_bytes == 4 * page
    clock[0] = 1010.0
    h.on_rank_states([])  # long stalled: capped at what the rank holds
    assert g._claim_bytes == held * page
    monkeypatch.undo()
    g._t_claim = 0.0
    d.pump()
    d.hub.tick()
    d.pump()
    assert g.counters["claims_sent"] >= 1 and g._held_blocks < held, (g._held_blocks, held)
    d.check()
    # admitted: no longer waiting, forgotten; a rank holding nothing at rest claims nothing
    h.executor.active_requests = [decode]
    h.on_rank_states([])
    assert g._init_seen == {}
    g._held_blocks, g._claim_bytes, g._t_init_claim = 0, 0, 0.0
    g._init_seen = {77: time.monotonic() - 5.0}
    g.gen_init_wait(time.monotonic(), {77: 2 * TPB})
    assert g._claim_bytes == 0


def test_ctx_vram_pool_takes_units_from_a_full_host():
    """ctx pool: a host that has to make room moves at-rest units into a ctx GPU's free space (pages lent outside the
    reuse tree, slots reported back); later turns read them from there; drops give the pages back."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, ctx_pool=True, sets={"ctx_hold": True},
                   arena_slots={FA: 30, WIN: 12}, gpu_slots={FA: 400, WIN: 200})
    r = d.ctx(0)
    g = d.gen(0)
    convs = [toks(900 + i, 23) for i in range(8)]
    for rnd in range(3):
        for i, conv in enumerate(convs):
            rid, ref, c, m = d.ctx_request(r, conv, expect_gen=True)
            grid, gc = d.handoff(r, c, g, ref, conv)
            d.ctx_free(r, rid, c)
            d.gen_end(g, grid, gc)
            d.hub.tick()
            d.pump()
            d.check()
            convs[i] = conv + toks(1000 * rnd + i, 4)
    svc = d.svc.counters
    assert svc["move_pull_sent"] > 0, dict(svc)
    assert r.counters["lent_fa_blocks"] + r.counters["lent_snaps"] > 0, dict(r.counters)
    assert r.counters["ready_hit"] > 0
    assert r.counters["drop_fa_lent"] > 0, dict(r.counters)  # drops of units in lent pages give the pages back
    # a unit in lent pages moves out again (a demotion from this GPU to a host): once every such move was refused
    lent = np.asarray(sorted(r._fa_lent)[:2], np.int64)
    dst = P.global_slot(int(r.own_arena), np.asarray([0, 1], np.int64))
    before = r.counters["move_failed"]
    r._start_move({"id": 999999, "kind": "fa", "src_slots": P.pack(lent), "dst_slots": P.pack(dst), "dst": 0,
                   "reason": "demote"})
    assert r.counters["move_failed"] == before and r._moves and r._moves[-1][0] == 999999
    r._moves.pop()


def test_a_ctx_lands_a_prefix_from_its_own_pool_by_a_copy_on_its_gpu():
    """ctx VRAM pool: the first request's prompt rests in the ctx's own pool, and a second request on that ctx lands it
    from there: a copy on its own GPU, on the landing's stream, never a NIC transfer to itself (NIXL refuses one, and
    so does the fake world)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, ctx_pool=True)
    r = d.ctx(0)
    conv = toks(5, 41)
    rid, ref, c, m = d.ctx_request(r, conv)
    d.ctx_free(r, rid, c)
    peers = []
    nic = r.be.nic_transfer
    r.be.nic_transfer = lambda op, ls, lsl, arena, rs, stripe=None: (peers.append(bytes(arena.get("nic") or b"")),
                                                                     nic(op, ls, lsl, arena, rs, stripe=stripe))[1]
    r.be.own_streams = True
    r.be.stream_log.clear()
    rid2, _, c2, m2 = d.ctx_request(r, conv + toks(6, 10))
    assert m2 == (len(conv) - 1) // TPB and r.counters["ready_hit"] == 1
    assert {k for k, v in r.counters.items() if k.startswith("load_bytes_") and v} == {"load_bytes_self"}
    assert r.counters["load_bytes_self"] >= m2 * PAGE_BYTES[FA]
    assert ("copy", "land1") in r.be.stream_log  # (on the landing's stream)
    assert r.cfg.name.encode() not in peers and d.world.nic_self == 0
    d.ctx_free(r, rid2, c2)
    d.check()


def test_landing_without_pages_claims_and_retries(monkeypatch):
    """No pages for a landing's receive slots: the rank claims room (FREE with a shortfall) and lands it again
    shortly instead of computing the request."""
    d, nxt = _two_rank_world()
    r1 = d.ctx(1)
    real = r1.be.receive_alloc
    calls = {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        return None if calls["n"] == 1 else real(*a, **kw)

    monkeypatch.setattr(r1.be, "receive_alloc", flaky)
    r1.landing_retry_s = 0.0
    seen = []
    send = r1.ch.send
    monkeypatch.setattr(r1.ch, "send", lambda m: (seen.append(m), send(m))[1])
    rid, ref, c, m = d.ctx_request(r1, nxt, expect_gen=True)
    assert m == 10 and calls["n"] == 2 and r1.counters["landing_claims"] == 1
    assert any(x.get("t") == "free" and x.get("shortfall") for x in seen)
    d.ctx_free(r1, rid, c)
    d.check()


def test_core_switches_by_name():
    """--set: core switches by name (the age ladder, secondary copies' places); an unknown switch, or the removed
    forecast green line, stops the directory build."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, sets=priors.sets(ladder=True, hot_window_s=5))
    pol = d.svc.cfg.policy
    assert pol.green == "watermark" and pol.ladder is True and pol.hot_window_s == 5.0
    d2 = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, sets={"copies": True, "copies_at": "gen,host"})
    assert d2.svc.cfg.policy.copies_at == ("gen", "host")
    for bad in ({"no_such_switch": 1}, {"green": "forecast"}, {"rewind_adaptive": True}):
        with pytest.raises(ValueError):
            Deployment(ctx_nodes=1, gen_nodes=0, per_node=1, sets=bad)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_secondary_copies_are_read_and_reclaimed(seed):
    """Secondary copies (--set copies=1): after a hand-off the ctx keeps its pages as a secondary (free space for the
    directory, held by the engine); a later turn on that ctx copies them locally instead of loading them; a claim
    (demand about to land) makes the directory reclaim secondary copies (drops, no copies) before it moves any main
    copy."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True, sets={"copies": True},
                   watermarks={"ctx": (0.0, 0.0)})
    assert all(r.copies for r in d.ranks.values())
    rc, g = d.ctx(0), d.gen(0)
    conv = toks(70 + seed, 41)
    prev_k = 0  # (read from the second turn on)
    for turn in range(3):
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        if turn:
            assert m >= prev_k, (turn, m, prev_k)  # (its own tree may hold the prompt's last full block too)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(g, grid, gc)
        d.check()
        prev_k = (len(conv) - 1) // TPB
        conv = conv + toks(400 + 10 * seed + turn, 7)
    core = d.svc.core
    st = core.ls[d.svc.parts[rc.cfg.name].loc]
    assert st.secondary_total() > 0 and core.counters["secondary_made_bytes"] > 0
    assert d.svc.counters["load_fa_self_blocks"] > 0, "a later turn read the ctx's own secondary copy"
    held = rc._held_blocks
    assert held > 0
    # a claim larger than the free pages (and within free + secondary copies): secondary copies go (reclaim drops),
    # nothing moves
    moves0 = d.svc.counters["move_demote_done"] + d.svc.counters["move_spill_done"]
    rc._send_free(shortfall=int(rc.be.free_bytes()[FA]) + 3 * PAGE_BYTES[FA])
    d.pump()
    assert d.svc.counters["claims_as_demand"] == 1
    assert d.svc.counters["drop_gpu_ctx_fa_reclaim"] > 0, dict(d.svc.counters)
    assert rc._held_blocks < held
    assert d.svc.counters["move_demote_done"] + d.svc.counters["move_spill_done"] == moves0
    d.check()


WAVE2 = priors.sets(copies=True, fork_snapshots=True, fork_min_blocks=2, ladder=True)


@pytest.mark.parametrize("seed,wave2", [(0, False), (1, False), (2, True), (3, True), (4, True), (5, True)])
def test_secondary_copies_random_world(seed, wave2):
    """Secondary copies under pressure (with wave2: also fork-point snapshots and the age ladder): forks,
    interleavings, small memories; held pages and directory copies agree."""
    rng = random.Random(500 + seed)
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 140, WIN: 70},
                   arena_slots={FA: 50, WIN: 24}, delay=rng.choice([0, 2]), free_report_s=0.0,
                   gen_pool=bool(seed % 2), ctx_pool=wave2 and seed >= 4,
                   sets=(dict(WAVE2, ctx_hold=True) if seed >= 4 else WAVE2) if wave2 else {"copies": True})
    convs = [toks(9000 * seed + i, rng.randint(9, 40)) for i in range(8)]
    for step in range(50):
        i = rng.randrange(len(convs))
        conv = convs[i]
        rc, g = d.ctx(rng.randrange(2)), d.gen(rng.randrange(2))
        try:
            rid, ref, c, m = d.ctx_request(rc, conv, chunk=rng.choice([4, 8, 100]), expect_gen=True)
            grid, gc = d.handoff(rc, c, g, ref, conv)
        except MemoryError:
            d.hub.tick()
            d.pump()
            continue
        if rng.random() < 0.5:
            d.ctx_free(rc, rid, c)
            d.gen_end(g, grid, gc)
        else:
            d.gen_end(g, grid, gc)
            d.ctx_free(rc, rid, c)
        d.hub.tick()
        d.pump()
        d.check()
        if rng.random() < 0.25:
            cut = rng.randint(1, max(1, len(conv) - 1))
            convs.append(conv[:cut] + toks(rng.randrange(10**6), rng.randint(3, 12)))
        convs[i] = conv + toks(rng.randrange(10**6), rng.randint(1, 15))
        if len(convs[i]) > 120:
            convs[i] = toks(rng.randrange(10**6), 10)
    assert d.svc.core.counters["secondary_made_bytes"] > 0
    assert sum(r.counters["ready_hit"] for r in d.ranks.values()) > 0


def _turn(d, rc, g, conv):
    rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
    grid, gc = d.handoff(rc, c, g, ref, conv)
    d.ctx_free(rc, rid, c)
    d.gen_end(g, grid, gc)
    d.check()
    return m


def test_fork_snapshot_taken_during_the_prefill():
    """Fork-point snapshots (--set fork_snapshots=1): a request that matches a chain past every snapshot it could resume
    from recomputes up to the fork point and snapshots the window there on its way; the next branch of that fork
    resumes at the fork point."""
    # each turn on its own ctx rank: no rank's own reuse tree has the prefix
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=3, sets=priors.sets(fork_snapshots=True, fork_min_blocks=2))
    g = d.gen(0)
    a = toks(1, 40)  # 9 blocks, its end snapshot covers resumes at blocks 7..9 (rewind 2 blocks)
    assert _turn(d, d.ctx(0), g, a) == 0
    rc = d.ctx(1)
    b = a[:24] + toks(2, 17)  # branches after block 6: matches 6 blocks, nothing to resume at
    assert _turn(d, rc, g, b) == 0
    assert d.svc.counters["plan_fork_points"] == 1 and d.svc.counters["fork_snap_published"] == 1, \
        dict(d.svc.counters)
    assert rc.counters["fork_snaps"] == 1
    core = d.svc.core
    sn = core.index[P.key_list(P.chain_keys(np.asarray(b, np.int64), TPB, 6))[5]].snaps[6]
    assert sn.kind == "fork" and len(sn.slots) == rc.win_blocks
    c = a[:24] + toks(3, 13)  # another branch of the same fork: resumes at the fork point
    assert _turn(d, d.ctx(2), g, c) == 6
    assert core.counters["fork_hits"] >= 1


def test_a_landing_that_raises_fails_alone():
    """A publish raised inside the landing check; the list of landings in flight was never updated, every pump met
    the same (already verified) landings again and raised again: that rank landed nothing for the rest of the run. Now
    the landing that raised fails (the request computes) and the others go on."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    a, b = toks(801, 41), toks(802, 41)
    _turn(d, r0, g, a)
    _turn(d, r0, g, b)
    real = r1.be.receive_publish
    calls = []

    def publish_once_bad(rs, ev, sl):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("History length cannot exceed capacity")
        return real(rs, ev, sl)

    r1.be.receive_publish = publish_once_bad
    assert _turn(d, r1, g, a + toks(803, 9)) == 0, "the landing that raised: computed"
    assert r1.counters["landing_error"] == 1 and r1.counters["pump_error"] == 0
    assert _turn(d, r1, g, b + toks(804, 9)) == 10, "the next one lands"
    d.check()


def test_ctx_claims_the_whole_prompt_of_waiting_requests():
    """Secondary copies on a ctx fill the pages the scheduler needs for a waiting prompt (it admits a first chunk
    only when the whole prompt fits); the rank's FREE reports claim the prompt, the directory reclaims secondary copies
    (without it the waiting prompt stalled)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, sets={"copies": True}, watermarks={"ctx": (0.0, 0.0)},
                   gpu_slots={FA: 80, WIN: 60}, free_report_s=0.0)
    rc, g = d.ctx(0), d.gen(0)
    rc.ctx_claim_reserve_tokens = 0
    for i in range(4):
        _turn(d, rc, g, toks(800 + i, 40))
    st = d.svc.core.ls[d.svc.parts[rc.cfg.name].loc]
    assert st.secondary_total() > 0
    free_pages = rc.be.free_bytes()[FA] // PAGE_BYTES[FA]
    n = (free_pages + 6) * TPB
    rc.exec_admit(999, "big", np.asarray(toks(900, n), np.int32), n, None, None, True)
    d.pump()
    assert d.svc.counters["claims_as_demand"] > 0
    assert d.svc.counters["drop_gpu_ctx_fa_reclaim"] > 0, dict(d.svc.counters)
    assert rc.be.free_bytes()[FA] // PAGE_BYTES[FA] >= free_pages + 6


def test_recomputed_blocks_keep_the_main_digest_when_the_gen_keeps_its_copy(monkeypatch):
    """Gen pool: a turn that recomputes a chain the gen already holds (its landing failed) has bytes that differ in
    the last bits (batch-dependent numerics, simulated); the gen keeps its older copy as the main copy, so the older
    digest stays valid and the recomputation's is an alternative. The next turn lands from the gen with no mismatch
    (without this, landings refused whole chains)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True, checksum=1)
    g = d.gen(0)
    conv = toks(61, 41)
    _turn(d, d.ctx(0), g, conv)
    conv = conv + toks(62, 9)
    r1 = d.ctx(1)
    real_alloc, real_write = r1.be.receive_alloc, r1.be.k.write_pattern
    monkeypatch.setattr(r1.be, "receive_alloc", lambda *a, **kw: None)  # the landing cannot start: a miss
    r1.landing_claim_s = 0.0

    k1 = (41 - 1) // TPB  # the first turn's chain

    def perturbed(c, b0, b1):  # the recomputation's bytes of the first turn's blocks differ from the first writer's
        real_write(c, b0, b1)
        mem = d.world.mem[("gpu", r1.be.k.name)]
        for j in range(b0, min(b1, k1)):
            if c.fa[j] >= 0:
                mem[FA][0][c.fa[j]] = mem[FA][0][c.fa[j]] ^ 1

    monkeypatch.setattr(r1.be.k, "write_pattern", perturbed)
    rid, ref, c, m = d.ctx_request(r1, conv, expect_gen=True)
    assert m == 0  # recomputed in full
    monkeypatch.setattr(r1.be, "receive_alloc", real_alloc)
    monkeypatch.setattr(r1.be.k, "write_pattern", real_write)
    grid, gc = d.handoff(r1, c, g, ref, conv)
    d.ctx_free(r1, rid, c)
    d.gen_end(g, grid, gc)
    assert d.svc.digests_alt, "the recomputation's digests are alternatives, the gen's older copy stays the main copy"
    conv = conv + toks(63, 9)
    rid, ref, c, m = d.ctx_request(d.ctx(0), conv, expect_gen=True)  # lands from the gen's copy: checks pass
    assert m > 0 and d.ctx(0).counters["checksum_fa_blocks"] > 0


def test_held_pages_changed_under_atrium_are_reported():
    """Checksum mode: sampled pages of each hold are digested when it is made and re-read while held; a held page
    the engine overwrote is counted (diagnostic for the gen pool's mismatches)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, gen_pool=True, checksum=1)
    g = d.gen(0)
    _turn(d, d.ctx(0), g, toks(71, 41))
    assert g._held_dg
    g._check_held()
    assert g.counters["held_checked"] > 0 and g.counters["held_changed"] == 0
    sl = next(iter(g._held_dg))
    mem = d.world.mem[("gpu", g.be.k.name)]
    mem[FA][0][sl] = mem[FA][0][sl] ^ 1
    g._check_held()
    assert g.counters["held_changed"] == 1


def test_claim_digests_compare_the_gens_pages_with_the_ctxs():
    """Checksum mode: the gen digests the pages it claims (at the blocks the ctx sampled); the service compares them
    block by block with what the ctx had (its own digest where it computed the block, the directory's where it landed
    it). A transfer that left other bytes in the gen's pages is reported at the claim, with where; a clean one is not
    (every scenario above runs with it)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, checksum=1)
    rc, g = d.ctx(0), d.gen(0)
    conv = toks(81, 41)
    _turn(d, rc, g, conv)
    assert d.svc.counters["claim_dg_checked"] > 0 and d.svc.counters["claim_dg_bad"] == 0
    assert g.counters["adopt_digest_checked"] > 0 and g.counters["adopt_digest_changed"] == 0
    assert g.counters["adopt_slots_moved"] == 0
    # a transfer that wrote other bytes into the gen's pages (here: one page flipped after the copy)
    d.expect_claim_bad = True
    conv = conv + toks(82, 9)
    rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
    real = g.exec_received

    def corrupt(rid_, ref_, cache, pn, tokens=None, salt=None):
        mem = d.world.mem[("gpu", g.be.k.name)]
        for j in range(len(cache.fa)):
            if cache.fa[j] >= 0:
                mem[FA][0][cache.fa[j]] = mem[FA][0][cache.fa[j]] ^ 1
        return real(rid_, ref_, cache, pn, tokens, salt)

    g.exec_received = corrupt
    d.handoff(rc, c, g, ref, conv)
    assert d.svc.counters["claims_dg_bad"] == 1 and d.svc.counters["claim_dg_bad"] > 0


def test_landed_blocks_rebased_onto_the_tree_carry_their_own_digest(monkeypatch):
    """The gen-made copies that mismatched: a ctx lands a chain whose main copy holds one
    computation's bytes; publishing the receive cache rebases the blocks this rank's reuse tree already has onto the
    tree's pages, which hold an earlier computation's bytes (MoE numerics differ in the last bits between batches).
    The request then computes on, and hands off, the tree's bytes. The ctx must report those bytes' digests, so the
    copy that becomes the main copy carries its own digest: no claim mismatch, no later landing refused."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, checksum=1)
    d.flips = (1, 2)
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    conv = toks(91, 41)
    k1 = (41 - 1) // TPB
    writers = {}

    def perturb(rank, flip):
        real = writers.setdefault(rank.cfg.name, rank.be.k.write_pattern)

        def w(c, b0, b1):
            real(c, b0, b1)
            mem = d.world.mem[("gpu", rank.be.k.name)]
            for j in range(b0, min(b1, k1)):
                if c.fa[j] >= 0:
                    mem[FA][0][c.fa[j]] = mem[FA][0][c.fa[j]] ^ flip
        rank.be.k.write_pattern = w if flip else real

    # turn 1 on ctx 0: bytes "X" (its reuse tree keeps them)
    perturb(r0, 1)
    _turn(d, r0, g, conv)
    perturb(r0, 0)
    # turn 2 on ctx 1 recomputes the chain (its landing cannot start): bytes "Y" become the main copy
    conv = conv + toks(92, 9)
    perturb(r1, 2)
    real_alloc = r1.be.receive_alloc
    r1.be.receive_alloc = lambda *a, **kw: None
    r1.landing_claim_s = 0.0
    assert _turn(d, r1, g, conv) == 0
    perturb(r1, 0)
    r1.be.receive_alloc = real_alloc
    # turn 3 on ctx 0 lands the chain from the main copy ("Y", checked); the publish rebases onto the tree's "X"
    conv = conv + toks(93, 9)
    assert _turn(d, r0, g, conv) > 0
    assert r0.counters["landed_rebased_blocks"] > 0
    # turn 4 on ctx 1 lands what turn 3 handed off ("X" now the main copy): no mismatch anywhere
    conv = conv + toks(94, 9)
    assert _turn(d, r1, g, conv) > 0
    assert d.svc.counters["claim_dg_checked"] > 0 and d.svc.counters["claim_dg_bad"] == 0
    assert all(r.counters["checksum_bad"] == 0 for r in (r0, r1))


def test_recomputed_blocks_keep_every_digest():
    """Whole chains were refused at landings (235 of 280 sampled blocks) from a gen host main copy. A later
    request recomputed a shared prefix, its claim replaced the key's digest, and the directory's single copy of those
    blocks (how is not pinned down: e.g. a spill deduped onto a copy a lease kept) held the earlier computation's bytes.
    Every computation's digest now stays valid for the key (the first one primary)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=3, checksum=1)
    d.flips = (1, 2)
    r0, r1, r2, g = d.ctx(0), d.ctx(1), d.ctx(2), d.gen(0)
    shared = toks(95, 41)
    k1 = (41 - 1) // TPB
    writers = {}

    def perturb(rank, flip):
        real = writers.setdefault(rank.cfg.name, rank.be.k.write_pattern)

        def w(c, b0, b1):
            real(c, b0, b1)
            mem = d.world.mem[("gpu", rank.be.k.name)]
            for j in range(b0, min(b1, k1)):
                if c.fa[j] >= 0:
                    mem[FA][0][c.fa[j]] = mem[FA][0][c.fa[j]] ^ flip
        rank.be.k.write_pattern = w if flip else real

    keys = P.key_list(P.chain_keys(np.asarray(shared, np.int64), TPB, k1))
    perturb(r0, 1)
    _turn(d, r0, g, shared + toks(96, 9))  # bytes "X" of the shared prefix
    perturb(r0, 0)
    first = [d.svc.digests[k] for k in keys]
    perturb(r1, 2)
    r1.be.receive_alloc, real_alloc = (lambda *a, **kw: None), r1.be.receive_alloc
    r1.landing_claim_s = 0.0
    assert _turn(d, r1, g, shared + toks(97, 9)) == 0  # recomputes it: bytes "Y"
    perturb(r1, 0)
    r1.be.receive_alloc = real_alloc
    assert [d.svc.digests[k] for k in keys] == first, "the first computation's digest stays"
    assert all(d.svc.digests_alt.get(k) for k in keys), "the recomputation's is valid too"
    assert d.svc.counters["digest_alts"] == k1
    assert _turn(d, r2, g, shared + toks(98, 9)) == k1  # lands from the main copy, whichever bytes it kept
    assert r2.counters["checksum_bad"] == 0 and r2.counters["checksum_fa_blocks"] >= k1


@pytest.mark.parametrize("key,handoff_main", [("handoff_main", "gen")])
def test_shared_prefix_while_a_sharer_decodes(key, handoff_main):
    """Without a gen pool, most misses in a run were "excluded", cut at block 0. Every hand-off made the gen
    the main copy of the whole prefix, the shared system prompt included, so while any sharer decoded, every other
    session's lookup was cut at the gen's GPU (not readable without a gen pool): the cut is counted."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=4, sets=priors.sets(fork_snapshots=True, fork_min_blocks=2,
                                                                          **{key: handoff_main}))
    g = d.gen(0)
    sysp = toks(5, 24)
    convs = [sysp + toks(100 + i, 17) for i in range(4)]
    _turn(d, d.ctx(0), g, convs[0])  # computes the system prompt
    _turn(d, d.ctx(1), g, convs[1])  # a second branch snapshots the fork point (block 6)
    rid, ref, c, m = d.ctx_request(d.ctx(2), convs[2], expect_gen=True)
    assert m == 6
    grid, gc = d.handoff(d.ctx(2), c, g, ref, convs[2])
    d.ctx_free(d.ctx(2), rid, c)
    m4 = _turn(d, d.ctx(3), g, convs[3])  # while session 2 decodes
    d.gen_end(g, grid, gc)
    d.check()
    assert m4 == 0 and d.svc.core.counters["lookup_cut_excluded"] == 1
    # the fourth's claim of the system prompt on the gen that holds the third's copy: untracked, as duplicates
    c = d.svc.counters
    assert c["claim_untracked_blocks"] == c["claim_untracked_dup_blocks"] > 0 and not c["claim_untracked_other_blocks"]


def test_gen_done_before_the_ctx_prefill_report():
    """The gen decoded and finished before the ctx's prefill report reached the service (its claim
    waited, buffered). The GEN_DONE was answered "release": the request never ended (its chain's main copy stayed "in
    flight" on the gen, every later lookup was cut there) and the late claim made released gen pages the main copy. Now
    the GEN_DONE waits for the claim; the request ends after it; the next turn lands the whole previous prompt."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    rc, g = d.ctx(0), d.gen(0)
    conv = toks(111, 41)
    held = []
    send = rc.ch.send

    def delay_prefill(m):
        if m.get("t") == P.PREFILL:
            held.append(m)
        else:
            send(m)

    rc.ch.send = delay_prefill
    rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
    assert held, "the prefill report is held back"
    grid, gc = d.handoff(rc, c, g, ref, conv)          # the gen claims (buffered at the service)
    d.gen_end(g, grid, gc)                             # ... and finishes decoding before the report
    assert d.svc.counters["gen_done_buffered"] == 1 and d.svc.counters["gen_done_untracked"] == 0
    rc.ch.send = send
    for mm in held:                                    # the report arrives: claim, then the request ends
        send(mm)
    d.pump()
    d.ctx_free(rc, rid, c)
    d.hub.tick()
    d.pump()
    d.check()
    assert d.svc.counters["gen_done_after_claim"] == 1
    assert ref not in d.svc.core.reqs, "the request ended"
    # the next turn on the other ctx rank lands the whole previous prompt (no cut at a gen main copy)
    conv2 = conv + toks(112, 9)
    rid2, ref2, c2, m2 = d.ctx_request(d.ctx(1), conv2, expect_gen=True)
    assert m2 == (len(conv) - 1) // TPB
    assert d.svc.core.counters["lookup_cut_excluded"] == 0


def test_first_chunk_without_a_reserved_snapshot_set_borrows_one():
    """At ctx saturation several first chunks start in one pass and the 2 reserved snapshot page sets
    ran out (33 of 240 prefills without an end snapshot; their next turns resumed one turn back). A first chunk that
    finds the reserve empty borrows a set on the spot."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
    rc, g = d.ctx(0), d.gen(0)
    rc.snap_reserve_target = 0
    while rc._snap_reserve:
        tags, _ = rc._snap_reserve.popleft()
        rc.be.release_window(tags)
    conv = toks(121, 41)
    _turn(d, rc, g, conv)
    assert rc.counters["snap_borrow_exec"] == 1 and rc.counters["snap_no_reserve"] == 0
    assert d.svc.counters["snap_published"] == 1


def test_landing_admission_budget_fcfs_and_census(fake_clock):
    """Requests landed their prefixes far ahead of their prefill and filled the ctx's HBM until nothing
    could be scheduled. Landings now wait for a per-rank budget (option A: prefix + prefill KV fit in the
    FA pool less a margin, less what the admitted requests still allocate, less the scheduler's slack); the census in
    the stats line says what the HBM holds. (On the fake clock: a FREE report or the queue's ageing on a loaded machine
    no longer reorders the landings.)"""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 160, WIN: 120}, clock=fake_clock)
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    convs = [toks(200 + i, 41) for i in range(6)]
    for conv in convs:  # first turns on rank 0: their chains end on the gen's host
        _turn(d, r0, g, conv)
    # FA pool 160 blocks; a landing: prefix 10 blocks, prefill 2.5, slack 10 + one chunk (3): the k-th one fits while
    # 160 - 12.5 k - 13 >= 160 x margin: two (122) but not three (109.5) with a margin of 0.72 (115.2)
    r1.land_margin = 0.72
    rids = []
    for i, conv in enumerate(convs):
        conv = conv + toks(300 + i, 9)
        d.rid += 1
        d.remember(np.asarray(conv, np.int64))
        r1.exec_admit(d.rid, f"f{i}", np.asarray(conv, np.int64), len(conv), None, None, True)
        rids.append((d.rid, f"f{i}", conv))
        d.pump()
    states = [r1._ctx[rid].state for rid, _, _ in rids]
    assert states.count("ready") == 2 and states.count("queued") == 4, states
    assert [s for s in states] == ["ready", "ready"] + ["queued"] * 4, "in arrival order"
    cen = r1._census()
    assert cen["landed_n"] == 2 and cen["queued_n"] == 4
    assert "landed 2/" in r1.stats_line()
    assert " | gc o" in r1.stats_line() and " log " in r1.stats_line()  # the process's GC and log handler state
    # the requests run in order: each start frees budget for the next queued landing
    for rid, ref, conv in rids:
        for _ in range(50):
            if not r1.exec_pending([rid]):
                break
            d.pump(5)
        assert not r1.exec_pending([rid]), (ref, r1._ctx[rid].state)
        kv = r1.be.k
        c = kv.new_cache(np.asarray(conv, np.int64), len(conv) - 1)
        assert len(c.fa) == (41 - 1) // TPB, "landed: the previous turn's whole prompt"
        pos = len(c.fa) * TPB
        kv.grow(c, -(-len(conv) // TPB))
        kv.write_pattern(c, pos // TPB, -(-len(conv) // TPB))
        r1.exec_chunk(rid, c, len(conv), True)
        kv.commit(c, len(conv))
        r1.exec_prefill_end(rid, c)
        d.pump()
        grid, gc = d.handoff(r1, c, g, ref, conv)
        d.ctx_free(r1, rid, c)
        d.gen_end(g, grid, gc)
    assert r1.counters["ready_hit"] == 6 and r1.counters["landings_queue_timeout"] == 0
    d.check()


def _order_world(aged: bool):
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 160, WIN: 120})
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    convs = [toks(600 + i, 41) for i in range(3)]
    for conv in convs:
        _turn(d, r0, g, conv)
    r1.land_hw = -1.0  # (nothing lands until all three wait)
    r1.land_aged_s = 0.0 if aged else 1e9
    # prefix 10 blocks each; prefill (1 + tail) / 4 blocks: A 5.5, C 3.5, B 1.5; admitted A, C, B
    rids = {}
    for name, i, tail in (("A", 0, 21), ("C", 1, 13), ("B", 2, 5)):
        conv = convs[i] + toks(700 + i, tail)
        d.rid += 1
        d.remember(np.asarray(conv, np.int64))
        r1.exec_admit(d.rid, name, np.asarray(conv, np.int64), len(conv), None, None, True)
        rids[name] = d.rid
        d.pump()
        if not r1._ctx[d.rid].planned:
            d.pump()  # a peer lookup may have buffered the PLAN for the next pool pass
    assert [r1._ctx[rids[n]].state for n in "ACB"] == ["queued"] * 3
    r1.land_hw = 0.9
    r1.land_margin = 0.74  # 118.4 of 160 (slack 13): see the cases below
    r1._pump_land_queue(force=True)
    d.pump()
    return d, r1, {n: r1._ctx[rid].state for n, rid in rids.items()}


def test_landing_order_waits_for_a_plan_deferred_by_a_peer_lookup(monkeypatch):
    """A peer lookup buffers the last PLAN; ordering starts after the next pool pass processes it."""
    admit = AtriumRank._job_admit

    def lookup_peer(rank, st):
        admit(rank, st)
        if st.ref == "B":
            loc = next(lid for lid, x in rank.locs.items() if x["role"] == "gen")
            assert rank._ask_peer(loc) is not None

    monkeypatch.setattr(AtriumRank, "_job_admit", lookup_peer)
    test_landings_go_in_the_schedulers_order()


def test_landings_go_in_the_schedulers_order():
    """Option A issues landings in the scheduler's order: requests waiting longer than land_aged_s first, oldest first,
    and one of those that does not fit holds back everything behind it; the others shortest prefill first, passing
    over one that does not fit."""
    # not aged: B (160 - 10 - 1.5 - 13 = 135.5), C (160 - 20 - 5 - 13 = 122) fit; A (106.5) does not
    d, r1, st = _order_world(aged=False)
    assert st == {"A": "queued", "B": "ready", "C": "ready"}, st
    # aged: A first (131.5); then C (150 - 10 - 5.5 - 3.5 - 13 = 118) does not fit and holds back B, which would (120)
    d, r1, st = _order_world(aged=True)
    assert st == {"A": "ready", "B": "queued", "C": "queued"}, st
    assert r1.counters["land_queue_waits"] >= 1


def test_admit_cut_at_a_gen_main_waits_for_the_spill():
    """In a run, 183 follow-ups were cut where the previous turn's chain still had its main copy on the gen GPU
    (its GEN_DONE and spill not in yet). Such an admit now waits (up to 1.5 s) and is answered once the request ends
    and its spill is under way: it lands the whole previous prompt."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    d.svc.excluded_wait_s = 1.5
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    conv = toks(611, 41)
    rid, ref, c, m = d.ctx_request(r0, conv, expect_gen=True)
    grid, gc = d.handoff(r0, c, g, ref, conv)
    d.ctx_free(r0, rid, c)
    # the next turn arrives while the gen has not reported its decode end
    nxt = conv + toks(612, 9)
    d.rid += 1
    d.remember(np.asarray(nxt, np.int64))
    r1.exec_admit(d.rid, "next", np.asarray(nxt, np.int64), len(nxt), None, None, True)
    d.pump()
    assert d.svc.counters["admit_parked"] == 1 and d.svc.parked
    d.gen_end(g, grid, gc)  # GEN_DONE: the request ends, its spill is ordered, the parked admit is answered
    d.pump()
    for _ in range(50):
        if not r1.exec_pending([d.rid]):
            break
        d.pump(5)
    assert r1._ctx[d.rid].landed == (len(conv) - 1) // TPB
    assert d.svc.core.counters["lookup_cut_excluded"] == 0


def test_ranks_measure_their_clock_offset_to_the_service():
    """CLOCK round trips: each rank keeps its offset to the service's clock (the metrics exporter aligns by it)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
    d.pump()
    for r in d.ranks.values():
        r._t_clock = 0.0
    d.pump()
    for r in d.ranks.values():
        assert r._clock_best is not None, r.cfg.name
        off, rtt = r._clock_best
        assert abs(off) < 1.0 and 0 <= rtt < 1.0  # (one process here: the same clock)


def test_a_metrics_meter_error_never_reaches_the_executor():
    """A meter call raised in the chunk hook (a C++ assertion behind a request attribute) and the ctx
    server was hard-killed. The adapter's meter wrapper swallows and counts such errors; attributes pass through."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.connector import _SafeMeter

    class Meter:
        hook_s = 0.0

        def chunk(self, request):
            raise RuntimeError("Assertion failed: getContextChunkSize is only possible during the context phase")

        def gate(self, *a):
            return "ok"

    m = _SafeMeter(Meter())
    assert m.chunk(object()) is None and m._errors == 1
    assert m.gate(1, 2) == "ok"
    m.hook_s += 0.5
    assert m.hook_s == 0.5


def test_prefill_report_waits_for_the_forward_without_blocking():
    """Checksum mode: the prefill report's digests read pages the forward wrote. It used to make the pool thread wait
    for the executor's step (a stream synchronize per prefill); now the report waits in a list until the forward's
    event is done, and the request's later jobs (adopt, ctx free) wait behind it, so the service still sees the
    prefill report first."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, checksum=1)
    rc, g = d.ctx(0), d.gen(0)
    real_done = rc.be.done
    left = {"n": 6}

    def slow_done(ev):
        if left["n"] > 0:
            left["n"] -= 1
            return False
        return real_done(ev)

    rc.be.done = slow_done
    conv = toks(901, 41)
    _turn(d, rc, g, conv)
    rc.be.done = real_done
    assert left["n"] == 0 and rc.counters["prefill_deferred"] == 1
    c = d.svc.counters
    assert c["prefills"] == 1 and c["claims"] == 1 and not c.get("prefill_unknown") and not c.get("claim_unknown")
    nxt = conv + toks(902, 9)
    assert _turn(d, rc, g, nxt) == 10, "the chain was published"


def test_held_prompt_tokens_and_the_landing_slack():
    """kv_hooks held_prompt_tokens: a landed, not started request's prefix is reported to the engine's page budget
    (which then does not claim it again); with the engine hook the landing budget needs no slack for that double
    count."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 160, WIN: 120})
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    convs = [toks(950 + i, 41) for i in range(3)]
    for conv in convs:
        _turn(d, r0, g, conv)
    # margin 0.72 (115.2 of 160): two landings fit with the slack (10 + 3 blocks), all three without it
    r1.land_margin = 0.72
    r1.engine_held_hook = True
    rids = []
    for i, conv in enumerate(convs):
        conv = conv + toks(960 + i, 9)
        d.rid += 1
        d.remember(np.asarray(conv, np.int64))
        r1.exec_admit(d.rid, f"h{i}", np.asarray(conv, np.int64), len(conv), None, None, True)
        rids.append(d.rid)
        d.pump()
    assert [r1._ctx[rid].state for rid in rids] == ["ready"] * 3
    assert all(r1.held_prompt_tokens(rid) == 10 * TPB for rid in rids)
    assert r1.held_prompt_tokens(12345) == 0


def test_engine_scheduler_reasons_reach_why_sec():
    """TensorRT-LLM kv_hooks on_ctx_pass: the scheduler's held context requests by reason are counted as
    sched_tokens / sched_pages / sched_other (reported next to sched_budget, not as its breakdown), and every pass
    reaches the ctx rank (its starvation guard), metrics on or off."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.connector import AtriumHooks
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics import schema as MS

    got = collections.Counter()
    passes = []

    class Meter:
        def why(self, reason, n=1, dev=None):
            got[reason] += n

    class Rank:
        role = "ctx"

        def exec_ctx_pass(self, reasons):
            passes.append(dict(reasons))

    h = object.__new__(AtriumHooks)
    h.rank = Rank()
    h._steps = Meter()
    h.on_ctx_pass({1: "token_budget", 2: "page_refused", 3: "page_refused", 4: "started_bound", 5: "cost_budget"}, [])
    assert got == {MS.WHY_SCHED_TOKENS: 2, MS.WHY_SCHED_PAGES: 2, MS.WHY_SCHED_OTHER: 1}
    h._steps = None
    h.on_ctx_pass({1: "token_budget"}, [])  # metrics off: no why_sec
    assert sum(got.values()) == 5 and passes == [{1: "token_budget", 2: "page_refused", 3: "page_refused",
                                                  4: "started_bound", 5: "cost_budget"}, {1: "token_budget"}]


def test_prefill_reports_count_how_scattered_the_pages_are():
    """Every prefill report counts its FA blocks and runs of consecutive slots, landed prefix and computed rest apart
    (ctx step tax: scattered pages)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
    rc, g = d.ctx(0), d.gen(0)
    conv = toks(971, 41)
    _turn(d, rc, g, conv)
    c = rc.counters
    assert c["runs_computed_blocks"] >= 1 and 1 <= c["runs_computed"] <= c["runs_computed_blocks"]
    assert not c.get("runs_landed_blocks")
    _turn(d, rc, g, conv + toks(972, 9))
    assert c["runs_landed_blocks"] >= 1 and 1 <= c["runs_landed"] <= c["runs_landed_blocks"]
    rc._count_runs(np.array([5, 6, 7, 9, 10, 2, -1]), 3)
    assert c["runs_landed_blocks"] >= 4 and c["runs_computed_blocks"] >= 4


def _prefill(d, rank, rid, tokens, chunk=12):
    """Run the prefill of an admitted request whose plan came back (ctx_request's second half)."""
    tokens = np.asarray(tokens, np.int64)
    Pn = len(tokens)
    kv = rank.be.k
    c = kv.new_cache(tokens, Pn - 1)
    m = len(c.fa)
    d.verify_cache(kv, c, tokens, m)
    pos = m * TPB
    while pos < Pn:
        end = min(Pn, pos + chunk)
        kv.grow(c, -(-end // TPB))
        kv.write_pattern(c, pos // TPB, -(-end // TPB))
        rank.exec_chunk(rid, c, end, end == Pn)
        kv.commit(c, end)
        pos = end
    rank.exec_prefill_end(rid, c)
    d.pump()
    return c, m


def test_dedupe_waits_for_the_request_computing_the_same_blocks():
    """In-flight dedupe (--set dedupe=1): a request whose next blocks another registered request is computing waits
    for that request's prefill report and lands them instead of computing them twice; one whose wait runs out (the
    computing request never reports) goes on as it would have."""
    d = Deployment(per_node=2, sets={"dedupe": True}, svc=priors.service(dedupe_min_tokens=4 * TPB))  # (1 + 1 nodes)
    r0, r1 = d.ctx(0), d.ctx(1)
    a = toks(71, 50)  # new to the world: 12 blocks
    d.rid += 1
    rid_a = d.rid
    d.remember(np.asarray(a, np.int64))
    r0.exec_admit(rid_a, "A", np.asarray(a, np.int64), len(a), None, None, True)
    for _ in range(100):  # (as ctx_request: its plan may wait a round in the rank's backlog behind a peer's export)
        if not r0.exec_pending([rid_a]):
            break
        d.pump(5)
    assert not r0.exec_pending([rid_a])  # A's plan: a miss; A is registered, computing blocks 0..11
    b = a[:44] + toks(72, 9)  # shares A's first 11 blocks
    d.rid += 1
    rid_b = d.rid
    d.remember(np.asarray(b, np.int64))
    r1.exec_admit(rid_b, "B", np.asarray(b, np.int64), len(b), None, None, True)
    d.pump()
    assert r1.exec_pending([rid_b]) and d.svc.counters["dedupe_parked"] == 1, dict(d.svc.counters)
    _prefill(d, r0, rid_a, a)  # A's prefill report releases B
    for _ in range(100):
        if not r1.exec_pending([rid_b]):
            break
        d.pump(5)
    assert not r1.exec_pending([rid_b])
    c = d.svc.counters
    assert c["dedupe_released_prefill"] == 1 and c["dedupe_gained_blocks"] >= 10, dict(c)
    cb, m = _prefill(d, r1, rid_b, b)
    assert m >= 10  # B landed A's blocks
    # a third request parked behind one that never reports: released when its wait runs out
    e = toks(73, 50)
    d.rid += 1
    rid_e = d.rid
    d.remember(np.asarray(e, np.int64))
    r0.exec_admit(rid_e, "E", np.asarray(e, np.int64), len(e), None, None, True)
    d.pump()
    f = e[:44] + toks(74, 9)
    d.rid += 1
    rid_f = d.rid
    d.remember(np.asarray(f, np.int64))
    r1.exec_admit(rid_f, "F", np.asarray(f, np.int64), len(f), None, None, True)
    d.pump()
    assert r1.exec_pending([rid_f]) and c["dedupe_parked"] == 2
    d.hub.deliver(d.svc.tick(time.monotonic() + d.svc.dedupe_wait_s + 1))
    d.pump()
    assert not r1.exec_pending([rid_f]) and c["dedupe_released_timeout"] == 1, dict(c)
    assert not d.svc.dd_parked
    # a rank holds at most dedupe_max_per_rank waiting admits (each takes one of its late-bind places)
    d.svc.dedupe_max_per_rank = 0
    h = toks(75, 50)
    d.rid += 1
    d.remember(np.asarray(h, np.int64))
    r0.exec_admit(d.rid, "H", np.asarray(h, np.int64), len(h), None, None, True)
    d.pump()
    k = h[:44] + toks(76, 9)
    d.rid += 1
    rid_k = d.rid
    d.remember(np.asarray(k, np.int64))
    r1.exec_admit(rid_k, "K", np.asarray(k, np.int64), len(k), None, None, True)
    d.pump()
    assert not r1.exec_pending([rid_k]) and c["dedupe_rank_full"] == 1 and c["dedupe_parked"] == 2


def test_ctx_parked_while_the_lookup_or_the_landing_runs():
    """kv_hooks ctx_parked (TensorRT-LLM late binding with TLLM_ADP_CTX_LATE_BIND_PARK): an admitted request counts as
    parked until it is schedulable -- while its plan is out and while its prefix lands -- and not after."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    conv = toks(81, 41)
    _turn(d, r0, g, conv)  # the chain is published (its prefix lands on r1 next)
    nxt = np.asarray(conv + toks(82, 9), np.int64)
    d.rid += 1
    rid = d.rid
    d.remember(nxt)
    r1.exec_admit(rid, "P", nxt, len(nxt), None, None, True)
    assert r1.ctx_parked(rid)  # its lookup is out
    seen_landing = False
    for _ in range(200):
        if not r1.exec_pending([rid]):
            break
        st = r1._ctx.get(rid)
        seen_landing |= st is not None and st.state in ("queued", "landing")
        assert r1.ctx_parked(rid)
        for r in d.ranks.values():
            r.pump(0)
    assert not r1.exec_pending([rid]) and not r1.ctx_parked(rid)
    assert r1.counters["ready_hit"] >= 1
    assert not r1.ctx_parked(10 ** 9)  # a request this rank never admitted


def test_rank_replaces_a_closed_trtllm_log_handler_each_log_period():
    """TRTLLM_ATRIUM_KEEP_LOG_HANDLERS=1 (rank.keep_log_handlers): a TRT-LLM asynchronous log handler that something
    closed (NIXL's dictConfig) is replaced at the rank's next log period, so the executor's log calls stay queued."""
    import io
    import logging

    class AsyncLike(logging.StreamHandler):
        def __init__(self, stream):
            super().__init__(stream)
            self._closed = False

        def close(self):
            self._closed = True
            super().close()

    log = logging.getLogger("TRT-LLM")
    saved = list(log.handlers)
    h = AsyncLike(io.StringIO())
    log.handlers = [h]
    try:
        d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=1)
        r0 = d.ctx(0)
        r0.cfg.log_s = 0.0
        h.close()
        r0.pump(0)
        assert log.handlers == [h] and r0.counters["log_handlers_reopened"] == 0  # knob off: left as it is
        r0.keep_log_handlers = True
        r0.pump(0)
        (new,) = log.handlers
        assert new is not h and new._closed is False and new.stream is h.stream
        assert r0.counters["log_handlers_reopened"] == 1
        r0.pump(0)
        assert r0.counters["log_handlers_reopened"] == 1
    finally:
        log.handlers = saved


def test_prefill_report_waits_for_the_forward_without_checksums():
    """Checksums off: the prefill report still goes only once the forward and the snapshot copies are done. With the
    report the service may order the snapshot moved to a host, a copy on the landing stream (or a NIC write) that does
    not wait for the executor's stream: sent earlier, that copy could read the window pages before the executor's
    snapshot copy wrote them."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, checksum=0)
    rc = d.ctx(0)
    held = {"ev": None, "on": True}
    real_event, real_done = rc.be.exec_event, rc.be.done

    def exec_event():
        held["ev"] = real_event()
        return held["ev"]

    rc.be.exec_event = exec_event
    rc.be.done = lambda ev: False if held["on"] and ev is not None and ev == held["ev"] else real_done(ev)
    conv = toks(905, 41)
    d.rid += 1
    rid = d.rid
    d.remember(np.asarray(conv, np.int64))
    rc.exec_admit(rid, "w0", np.asarray(conv, np.int64), len(conv), None, None, True)
    d.pump()
    _prefill(d, rc, rid, conv)  # (its pumps find the forward still running)
    assert rc.counters["prefill_deferred"] == 1 and not d.svc.counters.get("prefills"), "no report before the forward"
    held["on"] = False
    d.pump()
    assert d.svc.counters["prefills"] == 1 and d.svc.counters["snap_published"] == 1


def test_ctx_claim_leaves_out_a_landed_prefix_with_the_engine_hook():
    """The ctx's claim (ctx pool, secondary copies) asks for room for the prompts admitted here and not started. A
    landed prefix is allocated already (its receive cache: not in the free bytes); the engine's page budget claims it
    again only without the held_prompt_tokens hook, so with the hook the claim leaves it out (it used to count it
    twice)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 160, WIN: 120})
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    conv = toks(970, 41)
    _turn(d, r0, g, conv)
    conv = conv + toks(971, 9)
    d.rid += 1
    d.remember(np.asarray(conv, np.int64))
    r1.exec_admit(d.rid, "c0", np.asarray(conv, np.int64), len(conv), None, None, True)
    d.pump()
    st = r1._ctx[d.rid]
    assert st.state == "ready" and st.rs is not None and st.q == 10
    fa_tok = r1.be.page_bytes(r1.fa_lg) / TPB
    snap = r1.win_blocks * r1.be.page_bytes(r1.win_lg)
    r1.ctx_claim_reserve_tokens = 0
    r1.engine_held_hook = False
    assert r1._ctx_claim_need() == len(conv) * fa_tok + snap
    r1.engine_held_hook = True
    assert r1._ctx_claim_need() == (len(conv) - 10 * TPB) * fa_tok + snap


def test_metrics_chunk_tokens_leave_out_the_reused_prefix():
    """The metrics meter's chunk tokens (step_sec real tokens): the hook's position is absolute, so a hit's first
    chunk must not count its landed prefix (otherwise ctx real tokens summed to the ISLs, ~13x the computed ones).
    TensorRT-LLM's py_last_context_chunk gives (start, end); without it the landed prefix is the start."""
    from types import SimpleNamespace as NS

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.connector import _chunk_tokens

    st = NS(pos_done=0, landed=3)
    rank = NS(_ctx={7: st}, tpb=TPB)
    assert _chunk_tokens(rank, NS(py_request_id=7, py_last_context_chunk=(96, 160)), 160) == 64
    assert _chunk_tokens(rank, NS(py_request_id=7), 160) == 160 - 3 * TPB
    st.pos_done = 160
    assert _chunk_tokens(rank, NS(py_request_id=7, py_last_context_chunk=(None, None)), 200) == 40
    assert _chunk_tokens(rank, NS(py_request_id=8), 50) == 50


def test_dedupe_gain_counts_only_the_blocks_the_wait_added():
    """dedupe_gained_blocks: the resume point a parked admit gained by waiting, its plan after the wait less the one
    it had before (it counted the whole resume point: the shared prefix it would have landed anyway too)."""
    d = Deployment(per_node=2, sets={"dedupe": True}, svc=priors.service(dedupe_min_tokens=4 * TPB))  # (1 + 1 nodes)
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    x = toks(75, 25)  # an earlier turn: 6 blocks in the directory
    _turn(d, r0, g, x)
    a = x + toks(76, 28)  # A resumes at x's end and computes 7 more blocks
    d.rid += 1
    rid_a = d.rid
    d.remember(np.asarray(a, np.int64))
    r0.exec_admit(rid_a, "A2", np.asarray(a, np.int64), len(a), None, None, True)
    d.pump()
    assert not r0.exec_pending([rid_a])
    b = a[:48] + toks(77, 9)  # shares A's first 12 blocks
    d.rid += 1
    rid_b = d.rid
    d.remember(np.asarray(b, np.int64))
    r1.exec_admit(rid_b, "B2", np.asarray(b, np.int64), len(b), None, None, True)
    d.pump()
    assert d.svc.counters["dedupe_parked"] == 1, dict(d.svc.counters)
    q0 = next(iter(d.svc.dd_parked.values()))[0][1]["_dd_q0"]
    assert q0 > 0  # x's blocks: there before the wait
    _prefill(d, r0, rid_a, a)
    for _ in range(100):
        if not r1.exec_pending([rid_b]):
            break
        d.pump(5)
    cb, m = _prefill(d, r1, rid_b, b)
    c = d.svc.counters
    assert c["dedupe_released_prefill"] == 1 and m > q0
    assert c["dedupe_gained_blocks"] == m - q0, (dict(c), m, q0)


def test_one_rank_per_node_reports_the_node_processes():
    """(connector: the node's first process) every node_report_s the node's processes by anonymous memory are logged:
    the frontend's, client's and directory's footprints the hosts' reserve has to hold."""
    import types

    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=1)
    r0 = d.ctx(0)
    said = []
    r0.cfg.log = types.SimpleNamespace(info=said.append, warning=said.append, error=said.append)
    r0.node_report = lambda: [("-m tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service", 11, 3.2)]
    r0.node_report_s = 60.0
    r0.pump(0)
    assert any("node processes by anonymous memory" in m and "tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service" in m for m in said)
    n = len(said)
    r0.pump(0)
    assert not any("node processes" in m for m in said[n:])  # not before node_report_s


def _synthetic_hold(r, ref, slots):
    """A hold registered as _new_hold does, without the backend (its pages are slots of this rank's GPU)."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.rank import Hold

    r._hid += 1
    fa = np.asarray(slots, np.int64)
    h = Hold(r._hid, ref, None, fa, np.ones(fa.size, bool))
    r._holds[h.hid] = h
    r._holds_by_ref[ref].append(h.hid)
    r._slot_holds.add(h.hid, fa, np.arange(fa.size))
    r._held_blocks += fa.size
    return h


def test_a_page_kept_by_several_holds_is_kept_by_the_newest_only():
    """The reuse tree shares a common prefix's pages between requests: each request's hold kept them, and a page the
    directory never drops (a hot prefix) kept every such hold open for good with its KV cache object (seen: 3,741 open
    ctx holds of ~4 kept blocks after an hour, +7-14 GiB per ctx process, an OOM kill). Now the newest hold keeps
    a shared page and the older ones let it go, so they close once their own pages go."""
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=1)
    r = d.ctx(0)
    old = _synthetic_hold(r, "a", [900, 901, 902, 903, 950])
    new = _synthetic_hold(r, "b", [900, 901, 902, 903, 960])
    r._apply_tracked(new, np.ones(5, bool))
    assert not old.kept[:4].any() and old.kept[4] and new.kept.all()
    assert all(r._slot_holds[s] == [(new.hid, i)] for i, s in enumerate([900, 901, 902, 903]))
    assert [(hid, [int(x) for x in o]) for hid, o in r._to_release] == [(old.hid, [0, 1, 2, 3])]
    assert r.counters["hold_dedup_blocks"] == 4
    # the older hold's own page is dropped by the directory: nothing is left in it
    r._drop_fa(np.asarray([950], np.int64))
    assert not old.kept.any()


def test_a_drop_reaches_every_running_request_on_a_shared_page():
    """Two requests in flight share a prefix page; the pending map kept only the last one, so the other's hold kept a
    page the directory had dropped. Every running request on the page now hears of the drop."""
    import types

    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=1)
    r = d.ctx(0)
    a, b = types.SimpleNamespace(early_drops=None), types.SimpleNamespace(early_drops=None)
    r._expect_slots(a, np.asarray([700, 701]))
    r._expect_slots(b, np.asarray([701, 702]))
    r._drop_fa(np.asarray([701], np.int64))
    assert a.early_drops == {1} and b.early_drops == {0}
    r._forget_pending(a, [700, 701])
    assert r._pending_slots == {701: [(b, 0)], 702: [(b, 1)]}
    r._forget_pending(b, [701, 702])
    assert r._pending_slots == {}


def test_service_checksum_digest_maps_are_capped():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import _Capped

    m = _Capped(3)
    for k in range(10):
        m[k] = k
    assert list(m) == [7, 8, 9] and m.evicted == 7
    m[8] = 80  # an existing key: no eviction
    assert list(m) == [7, 8, 9] and m.evicted == 7
    assert m.setdefault(11, []) == [] and list(m) == [8, 9, 11]


def test_many_requests_leave_bounded_bookkeeping():
    """Hundreds of turns of conversations that share a system prompt, through the fakes (ctx and gen pools, checksums):
    the per-request and per-page bookkeeping of the ranks and the service stays bounded by the memories, not by the
    number of requests served."""
    rng = random.Random(5)
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 600, WIN: 1500}, arena_slots={FA: 120, WIN: 60},
                   delay=0, checksum=4, gen_pool=True, ctx_pool=True, sets={"ctx_hold": True})
    head = toks(424242, 4 * TPB)
    convs = [head + toks(i, rng.randint(9, 40)) for i in range(8)]
    sizes = []
    for step in range(240):
        i = rng.randrange(len(convs))
        conv = convs[i]
        rc, g = d.ctx(rng.randrange(2)), d.gen(rng.randrange(2))
        rid, ref, c, m = d.ctx_request(rc, conv, chunk=rng.choice([8, 13, 100]), expect_gen=True)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(g, grid, gc)
        d.hub.tick()
        d.pump()
        convs[i] = conv + toks(rng.randrange(10**6), rng.randint(1, 15))
        if len(convs[i]) > 160:
            convs[i] = head + toks(rng.randrange(10**6), 10)
        if step + 1 in (120, 240):
            sizes.append({n: (len(r._holds), len(r._slot_holds), len(r._pending_slots), len(r._ctx), len(r._gen))
                          for n, r in d.ranks.items()})
    for n, (holds, slots, pending, ctx, gen) in sizes[-1].items():
        assert pending == 0 and ctx == 0 and gen == 0, (n, sizes)
        assert holds <= 60 and slots <= 600, (n, sizes)  # by the GPU pool (600 FA slots), not by 240 requests
    assert len(d.svc.reqs) <= 8


def test_the_pool_thread_sleeps_while_only_paced_moves_run():
    """While every move in flight is a copy pacer job (whose end wakes the pool thread), the pool thread does
    not poll every 2 ms (each poll takes the interpreter lock from the executor thread); with any other kind of move
    in flight it still does."""
    import types

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer import PacedJob

    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    g = d.gen(0)
    assert not g._moves
    g._jobs.clear()
    g.be.pacer = types.SimpleNamespace(on_done=lambda: None)
    try:
        g._moves = [[1, PacedJob([], None, 0), 0.0, 0, "demote", None, 0, None, None]]
        g._landing, g._landing_retry, g._prefill_wait, g._pressure = {}, [], [], None
        assert g._wait_s() == 0.05
        g._moves.append([2, object(), 0.0, 0, "demote", None, 0, None, None])  # a plain CUDA event: polled
        assert g._wait_s() == 0.002
        g._moves = g._moves[:1]
        g.be.pacer.on_done = None  # no wake-up from the pacer: polled
        assert g._wait_s() == 0.002
    finally:
        g._moves = []
        del g.be.pacer


def test_the_pool_thread_reports_its_own_run_time():
    """Per stats period the pool thread's CPU / wall time per second, the longest pump and its main stage, and the
    stages that took longest (the interpreter lock it kept from the executor thread)."""
    import time

    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    conv = toks(10, 41)
    g = d.gen(0)
    rc = d.ctx(0)
    rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
    grid, gc = d.handoff(rc, c, g, ref, conv)
    d.gen_end(g, grid, gc)
    d.pump()
    p = g.prof
    assert p.pumps > 0 and p.wall_s >= 0 and p.max_ms >= 0 and p.stage_s
    line = p.line(time.monotonic())
    assert line.startswith("pool cpu ") and "longest" in line and "ms/s max" in line
    p.reset(time.monotonic())
    assert p.pumps == 0 and not p.stage_s


def test_gc_pauses_are_timed_per_generation():
    """The stats line reports the process's garbage collections (count, total and longest pause per
    generation since the last report)."""
    import gc

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics.gcpause import GcPauses

    g = GcPauses.get()
    g.line()  # (reset)
    gc.collect(2)
    line = g.line(reset=False)
    assert line.startswith("gc pauses ") and g.n[2] >= 1 and g.max[2] >= 0
    g.line()
    assert g.n == [0, 0, 0]
    # the service's record counts since the process started: a rank's report does not reset it
    s = g.summary()
    assert s["g2"]["n"] >= 1 and s["g2"]["max_ms"] >= 0 and "frozen" in s
