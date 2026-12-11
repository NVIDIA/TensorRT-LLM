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
"""KV round trip accounting soak against CPU fakes (no GPU, no native bindings).

Runs ``KV_ROUND_TRIP_SOAK_ROUNDS`` (default 10^4) seeded hand-off round trips per deployment through
``KvRoundTripCtxCore`` and
``KvRoundTripGenCore`` over the in-process loopback, with a randomized mix of outcomes: normal returns, early READYs,
READYs before the release, cancels and errors on the generation side, unsent and peer-off hand-offs on the
context side, generation ranks lost until the away TTL, deferred copies that pass the generation deadline (the
generation side aborting a return in flight), failed copies, context-side cancels during a return (a transport
error on a request whose copy is in flight, and a ``reset()`` of every context core while copies are in
flight), destinations that miss an ordinal (partial lands), requests sharing an away prefix that wait for the
chain's return or miss it, duplicate keeps, generation-side cached prefixes, shared prefixes, pipeline
stages agreeing on releases, the destination ladder (bounded wait, FA-room rung, worker budget), and a whole
generation server dying under a four-stage pipeline that learns of it stage by stage.

The fake KV cache manager here owns every page: each chain holds its full-attention pages, its windowed (SWA
endpoint) pages and its draft pages from separate pools, shared prefixes are reference counted, the return
reserve holds real pages of the GPU pool, and idle chains are evicted least recently used. Each page carries
one 64-bit word per generation rank; a released page is overwritten, and the loopback copy writes the
generation rank's words, so a land checks the returned bytes of every block it installs.

What the product decides, and is checked here: which ordinals a release asks to move (never below the
generation side's cached prefix or a duplicate keep, never more than the release cap), every
destination, land, abandon and give-back, the outcome of every plan, and the drain of every table and budget.
What the fake decides, and is therefore only a self-check of the fake: that a release moves only full-attention
pages (the windowed and draft pages and the shared prefix stay), the least-recently-used order and the bound on
idle chains. The native ``ChainAwayHandle`` makes those decisions; ``test_kv_round_trip_soak_gpu.py`` and
``test_kv_round_trip_windows_gpu.py`` check them on the real manager.

Checked every ``CHECK_EVERY`` steps and at the drain: every page of every pool is owned exactly once (free
list, reserve, destination in flight, chain or shared prefix) and the counts add up to the pool's
capacity; no destination is held by nobody. At the drain also: every ledger, hold, orphan, destination wait
and budget charge is empty, every handle is terminal, the admission deficit is back at its
start value, the context outcomes add up to the plans and the generation outcomes to the tracked records. Each
deployment asserts that the paths it is built for were reached.
"""

import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402

pytestmark = pytest.mark.cpu_only

records = F.records
core = F.core
transport = F.transport
CtxState = records.CtxState
GenState = records.GenState

TPB = 32
ROUNDS = int(os.environ.get("KV_ROUND_TRIP_SOAK_ROUNDS", "10000"))
CHECK_EVERY = 250
DT = 0.02  # clock seconds per executor iteration
CONC = 24  # requests in flight
SLOT_BYTES = 64 << 10
GPU_PAGES = 4096
HOST_PAGES = 4096
SWA_PAGES = 4096
DRAFT_PAGES = 8192
GEN_PAGES = 4096
IDLE_CHAINS = 96  # idle committed chains the fake radix keeps before it evicts
SWA_WINDOW = 2  # windowed endpoint blocks per chain
GARBAGE = np.uint64(0xDEADBEEFDEADBEEF)
_M64 = (1 << 64) - 1

STATE_PLANNED, STATE_AWAY, STATE_LANDED, STATE_DROPPED, STATE_RELEASED = range(5)


def _value(uid, ordinal, stage, gen_rank):
    """One generation rank's word of one block of one chain on one context stage.

    splitmix64 of the four keys; never 0 or the garbage word.
    """
    z = (
        uid * 0x9E3779B97F4A7C15 + ordinal * 0xBF58476D1CE4E5B9 + stage * 0x94D049BB133111EB
    ) & _M64
    z = (z + gen_rank * 0x2545F4914F6CDD1D) & _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    z ^= z >> 31
    return np.uint64(z | 1 if z != int(GARBAGE) else 3)


class Pool:
    """A pool of pages; ``mem`` holds one word per lane of each page.

    Lanes are the generation ranks on the context side and the context stages on the generation side.
    """

    def __init__(self, name, n, lanes):
        self.name = name
        self.n = n
        self.free = list(range(n - 1, -1, -1))
        self.mem = np.full((n, lanes), GARBAGE, dtype=np.uint64)

    def alloc(self, n):
        if n > len(self.free):
            return None
        return [self.free.pop() for _ in range(n)]

    def release(self, pages):
        for p in pages:
            self.mem[p] = GARBAGE
        self.free.extend(pages)

    def ptr(self, page, lane):
        return self.mem.ctypes.data + (int(page) * self.mem.shape[1] + int(lane)) * 8


class Dest:
    """A return destination: one slot per block ordinal at ``level``."""

    def __init__(self, kv, ordinals, level, from_reserve, slots):
        self.kv = kv
        self.ordinals = [int(o) for o in ordinals]
        self.level = level
        self.from_reserve = from_reserve
        self.slots = list(slots)
        self.num_slots = len(self.slots)
        self.consumed = False
        kv.live_dests[id(self)] = self

    def _empty(self):
        self.kv.live_dests.pop(id(self), None)
        self.slots, self.num_slots = [], 0


class Reserve:
    """The return slot reserve: free GPU pages set aside, pages granted to destinations.

    It has no ``quarantine``: KV round trip never quarantines a destination, so a call would fail the soak.
    """

    def __init__(self, kv, target):
        self.kv = kv
        self.target = target
        self.free = []
        self.granted = 0
        self.take_misses = 0
        self.partial_every = (
            0  # every n-th multi-block take misses its last ordinal (a fault of the fake)
        )
        self.takes = 0
        self.partial_takes = 0

    @property
    def owned(self):
        return len(self.free) + self.granted

    @property
    def deficit(self):
        return max(0, self.target - self.owned)

    def feed(self, page):
        if self.owned < self.target:
            self.kv.gpu.mem[page] = GARBAGE
            self.free.append(page)
            return True
        return False

    def take(self, ordinals, require_ready, prefer_runs):
        n = len(ordinals)
        if n == 0 or n > len(self.free):
            self.take_misses += 1
            return None
        self.takes += 1
        if self.partial_every and n > 1 and self.takes % self.partial_every == 0:
            # A destination that misses its last ordinal: the land leaves that block away (PARTIAL).
            ordinals = list(ordinals)[:-1]
            n -= 1
            self.partial_takes += 1
        slots = [self.free.pop() for _ in range(n)]
        self.granted += n
        return Dest(self.kv, ordinals, 0, True, slots)

    def give_back(self, dest):
        if not dest.slots:
            dest._empty()
            return
        if dest.from_reserve:
            for s in dest.slots:
                self.kv.gpu.mem[s] = GARBAGE
            self.free.extend(dest.slots)
            self.granted -= len(dest.slots)
        else:
            self.kv.pools[dest.level].release(dest.slots)
        dest._empty()

    def refill(self):
        need = self.target - self.owned
        if need > 0:
            got = self.kv.alloc(0, need, partial=True)
            self.free.extend(got)
            return len(got)
        if need < 0:
            n = min(-need, len(self.free))
            self.kv.gpu.release([self.free.pop() for _ in range(n)])
            return -n
        return 0

    def stats(self):
        return {"owned": self.owned, "free": len(self.free), "take_misses": self.take_misses}


class Prefix:
    """Full prompt blocks several chains share (a system prompt); never released by a hand-off."""

    def __init__(self, kv, uid, n_blocks):
        self.uid = uid
        self.n_blocks = n_blocks
        self.pages = kv.alloc(0, n_blocks)
        self.refs = 0
        if self.pages is not None:
            for o, p in enumerate(self.pages):
                kv.gpu.mem[p] = [_value(uid, o, kv.stage, g) for g in range(kv.n_gen)]


class Chain:
    """A committed chain of one context stage.

    Its FA pages by ordinal (level, page) above the shared prefix, its windowed endpoint pages and one draft
    page per block.
    """

    def __init__(self, kv, uid, rid, n_blocks, prefix, fa_pages, swa_pages, draft_pages):
        self.kv = kv
        self.uid = uid
        self.rid = rid
        self.n_blocks = n_blocks
        self.prefix = prefix
        self.shared_end = prefix.n_blocks if prefix is not None else 0
        self.present = {self.shared_end + i: (0, p) for i, p in enumerate(fa_pages)}
        self.swa = list(swa_pages)
        self.draft = list(draft_pages)
        self.swa_words = kv.swa.mem[self.swa].copy()
        self.draft_words = kv.draft.mem[self.draft].copy()
        self.handle = None
        self.idle = False
        self.evicted = False


class Handle:
    """The ChainAwayHandle surface the context core drives, over a ``Chain``."""

    def __init__(self, kv, chain, tag):
        self.kv = kv
        self.chain = chain
        self.tag = tag
        self.state = STATE_PLANNED
        self.away_set = set()

    @property
    def num_blocks(self):
        return self.chain.n_blocks

    def away(self, min_ordinal, end_ordinal, reserve, relax):
        if self.state != STATE_PLANNED:
            raise RuntimeError(f"away() in state {self.state}")
        c = self.chain
        end = c.n_blocks if end_ordinal < 0 else min(end_ordinal, c.n_blocks)
        beg = max(min_ordinal, c.shared_end)
        ords = [o for o in range(beg, end) if c.present.get(o, (1, 0))[0] == 0]
        # What the product must keep here: the generation side's cached prefix and a duplicate keep
        # (``SoakKv.floors``), and no release beyond the release cap.
        floor = self.kv.floors.get(c.uid, 0)
        if ords and ords[0] < floor:
            self.kv.errors.append(
                f"stage {self.kv.stage}: chain {c.uid} rid {c.rid} released from ordinal {ords[0]} "
                f"(min_ordinal {min_ordinal}) below its keep floor {floor}"
            )
        if self.kv.cap is not None and len(ords) > self.kv.cap:
            self.kv.errors.append(
                f"stage {self.kv.stage}: chain {c.uid} released {len(ords)} blocks over the cap {self.kv.cap}"
            )
        to_reserve = 0
        for o in ords:
            _, page = c.present.pop(o)
            if reserve is not None and reserve.feed(page):
                to_reserve += 1
            else:
                self.kv.gpu.release([page])
        self.away_set = set(ords)
        self.state = STATE_AWAY if ords else STATE_RELEASED
        self.kv.away_calls += 1
        return {
            "plan_blocks": c.n_blocks,
            "first_away_ordinal": ords[0] if ords else -1,
            "away_blocks": len(ords),
            "away_pages_by_level": (len(ords), 0, 0, 0),
            "slots_to_reserve": to_reserve,
            "kept_shared_blocks": max(0, min(c.shared_end, end) - min_ordinal),
            "kept_held_blocks": 0,
            "kept_missing_blocks": 0,
            "ignored_partial_leaf_siblings": 0,
        }

    def away_ordinals(self):
        return sorted(self.away_set)

    def prepare_return(self, level, ordinals):
        if level not in self.kv.pools:
            raise RuntimeError("no such cache level")
        slots = self.kv.alloc(level, len(ordinals))
        if slots is None:
            return None
        return Dest(self.kv, ordinals, level, False, slots)

    def land(self, dest, copy_stream, lbv, reserve):
        c = self.chain
        landed, back = 0, []
        for o, s in zip(dest.ordinals, dest.slots):
            if self.state == STATE_AWAY and o in self.away_set:
                self.kv.check_landed(c, o, dest.level, s)
                self.away_set.discard(o)
                c.present[o] = (dest.level, s)
                landed += 1
            else:
                back.append(s)
        if dest.from_reserve:
            self.kv.reserve.granted -= len(dest.slots)
            for s in back:
                self.kv.gpu.mem[s] = GARBAGE
            self.kv.reserve.free.extend(back)
        else:
            self.kv.pools[dest.level].release(back)
        dest._empty()
        dest.consumed = True
        if self.state == STATE_AWAY and not self.away_set:
            self.state = STATE_LANDED
        self.kv.check_windows(c)
        return {"landed": landed, "still_away": len(self.away_set), "skipped_not_away": len(back)}

    def abandon(self):
        n = len(self.away_set)
        self.away_set.clear()
        self.state = STATE_DROPPED
        return n

    def release(self):
        if self.state != STATE_PLANNED:
            raise RuntimeError(f"release() in state {self.state}")
        self.state = STATE_RELEASED

    def plan_chain_demote(self, from_block):
        return None

    def touch(self, from_ordinal, end_ordinal):
        return {"plan_blocks": self.chain.n_blocks, "touched_pages": 0, "refreshed_pages": 0}


class SoakKv:
    """The KVCacheManagerV2 surface of one context stage, with page-exact ownership."""

    def __init__(self, stage, n_gen, reserve_target):
        self.stage = stage
        self.n_gen = n_gen
        self.tokens_per_block = TPB
        self.slot_bytes = SLOT_BYTES
        self.gpu = Pool("gpu", GPU_PAGES, n_gen)
        self.host = Pool("host", HOST_PAGES, n_gen)
        self.swa = Pool("swa", SWA_PAGES, 1)
        self.draft = Pool("draft", DRAFT_PAGES, 1)
        self.pools = {0: self.gpu, 1: self.host}
        self.reserve = Reserve(self, reserve_target)
        self.live_dests = {}
        self.chains = {}  # uid -> Chain
        self.idle = []  # LRU of idle chains (oldest first)
        self.prefixes = {}
        self.room = True
        self.errors = []
        self.floors = {}  # chain uid -> lowest ordinal a release may move
        self.cap = None  # the context core's release cap in slots
        self.away_calls = 0
        self.max_chains = 0
        self.evictions = 0

    # ---- core surface ----
    def plan(self, kv_cache, tag):
        chain = kv_cache.chains[self.stage]
        h = Handle(self, chain, tag)
        chain.handle = h
        return h

    def has_room_for_context_tokens(self, n):
        return self.room and len(self.gpu.free) + self._evictable() >= -(-n // TPB) + 1

    def has_fa_room_slots(self, n):
        return self.room and len(self.gpu.free) + self._evictable() >= n

    # ---- pages ----
    def _evictable(self):
        return sum(sum(1 for lv, _ in c.present.values() if lv == 0) for c in self.idle)

    def alloc(self, level, n, partial=False):
        pool = self.pools[level]
        while len(pool.free) < n and self.idle:
            self.evict(self.idle[0])
        if len(pool.free) < n:
            if not partial:
                return None
            n = len(pool.free)
        return pool.alloc(n)

    def evict(self, chain):
        assert chain.handle is None or chain.handle.state not in (STATE_PLANNED, STATE_AWAY), (
            f"evicting chain {chain.uid} whose handle is in state {chain.handle.state}"
        )
        self.idle.remove(chain)
        for level, page in chain.present.values():
            self.pools[level].release([page])
        chain.present = {}
        self.swa.release(chain.swa)
        self.draft.release(chain.draft)
        chain.swa, chain.draft = [], []
        if chain.prefix is not None:
            chain.prefix.refs -= 1
            if chain.prefix.refs == 0:
                self.gpu.release(chain.prefix.pages)
                del self.prefixes[chain.prefix.uid]
        chain.evicted = True
        del self.chains[chain.uid]
        self.evictions += 1

    def make_idle(self, chain):
        if not chain.idle and not chain.evicted:
            chain.idle = True
            self.idle.append(chain)
        while len(self.idle) > IDLE_CHAINS:
            self.evict(self.idle[0])

    def prefill(self, uid, rid, n_blocks, prefix_uid, prefix_blocks):
        """Commit a chain (prefill); None when the pools cannot hold it now."""
        prefix = None
        if prefix_uid is not None and prefix_blocks < n_blocks:
            prefix = self.prefixes.get(prefix_uid)
            if prefix is None:
                prefix = Prefix(self, prefix_uid, prefix_blocks)
                if prefix.pages is None:
                    return None
                self.prefixes[prefix_uid] = prefix
        shared = prefix.n_blocks if prefix is not None else 0
        need = n_blocks - shared
        if len(self.swa.free) < SWA_WINDOW or len(self.draft.free) < n_blocks:
            while self.idle and (
                len(self.swa.free) < SWA_WINDOW or len(self.draft.free) < n_blocks
            ):
                self.evict(self.idle[0])
        fa = self.alloc(0, need)
        if fa is None:
            if prefix is not None and prefix.refs == 0:
                self.gpu.release(prefix.pages)
                del self.prefixes[prefix_uid]
            return None
        swa = self.swa.alloc(SWA_WINDOW)
        draft = self.draft.alloc(n_blocks)
        assert swa is not None and draft is not None
        for i, p in enumerate(fa):
            self.gpu.mem[p] = [_value(uid, shared + i, self.stage, g) for g in range(self.n_gen)]
        for i, p in enumerate(swa):
            self.swa.mem[p] = _value(uid, 1000 + i, self.stage, 0)
        for i, p in enumerate(draft):
            self.draft.mem[p] = _value(uid, 2000 + i, self.stage, 0)
        if prefix is not None:
            prefix.refs += 1
        chain = Chain(self, uid, rid, n_blocks, prefix, fa, swa, draft)
        self.chains[uid] = chain
        self.max_chains = max(self.max_chains, len(self.chains))
        return chain

    # ---- content checks ----
    def check_landed(self, chain, ordinal, level, slot):
        got = self.pools[level].mem[slot]
        want = [_value(chain.uid, ordinal, self.stage, g) for g in range(self.n_gen)]
        if not np.array_equal(got, np.asarray(want, dtype=np.uint64)):
            self.errors.append(
                f"stage {self.stage}: chain {chain.uid} rid {chain.rid} block {ordinal} landed at "
                f"level {level} slot {slot} with words {got.tolist()} != {want}"
            )

    def check_windows(self, chain):
        if not np.array_equal(self.swa.mem[chain.swa], chain.swa_words) or not np.array_equal(
            self.draft.mem[chain.draft], chain.draft_words
        ):
            self.errors.append(
                f"stage {self.stage}: chain {chain.uid}: windowed or draft pages changed"
            )

    def check_chain_content(self, chain):
        for o, (level, page) in chain.present.items():
            self.check_landed(chain, o, level, page)
        if chain.prefix is not None:
            for o, p in enumerate(chain.prefix.pages):
                got = self.gpu.mem[p]
                want = [_value(chain.prefix.uid, o, self.stage, g) for g in range(self.n_gen)]
                if not np.array_equal(got, np.asarray(want, dtype=np.uint64)):
                    self.errors.append(
                        f"stage {self.stage}: prefix {chain.prefix.uid} block {o} changed"
                    )
        self.check_windows(chain)

    # ---- accounting ----
    def check_pages(self):
        """Every page of every pool is owned exactly once."""
        owners = {0: [], 1: []}
        owners[0] += self.gpu.free
        owners[1] += self.host.free
        owners[0] += self.reserve.free
        granted = 0
        for d in self.live_dests.values():
            owners[d.level] += d.slots
            if d.from_reserve:
                granted += len(d.slots)
        assert granted == self.reserve.granted, (granted, self.reserve.granted)
        swa, draft = list(self.swa.free), list(self.draft.free)
        for c in self.chains.values():
            for level, page in c.present.values():
                owners[level].append(page)
            swa += c.swa
            draft += c.draft
        for p in self.prefixes.values():
            owners[0] += p.pages
        for level, pool in self.pools.items():
            got = owners[level]
            assert len(got) == pool.n and len(set(got)) == pool.n, (
                f"stage {self.stage} {pool.name}: {len(got)} owners, {len(set(got))} distinct, capacity {pool.n}"
            )
        for pool, got in ((self.swa, swa), (self.draft, draft)):
            assert len(got) == pool.n and len(set(got)) == pool.n, (
                pool.name,
                len(got),
                len(set(got)),
            )


class GenCache:
    def __init__(self, pool, pages):
        self.pool = pool
        self.pages = pages
        self.closed = False

    def close(self):
        assert not self.closed, "a generation cache closed twice"
        self.closed = True
        self.pool.release(self.pages)


class Rig:
    """Context stages and generation ranks joined by one loopback and one in-process wire."""

    def __init__(
        self,
        seed,
        n_ctx,
        n_gen,
        pp,
        config_kwargs,
        fail_copy_every=0,
        dup=False,
        partial_every=0,
    ):
        self.rng = np.random.default_rng(seed)
        self.n_ctx, self.n_gen, self.pp = n_ctx, n_gen, pp
        self.cfg = F.cfg(return_path="loopback", **config_kwargs)
        self.clock = F.Clock()
        self.wire = F.Wire()
        self.lb = transport.LoopbackTransport(
            copy_fn=self._copy, defer_copies=True, fail_copy_every=fail_copy_every
        )
        self.step_no = 0
        self.due = {}
        self.kv = []
        self.ctx = []
        self.gen = []
        self.gen_pools = [Pool(f"gen{g}", GEN_PAGES, n_ctx) for g in range(n_gen)]
        self.dup_on = dup
        target = self.cfg.reserve_slots(SLOT_BYTES)
        for r in range(n_ctx):
            kv = SoakKv(r, n_gen, target)
            kv.reserve.partial_every = partial_every
            c = core.KvRoundTripCtxCore(
                self.cfg,
                kv,
                self.lb.view(r),
                self.wire,
                instance_name="ctx",
                instance_rank=r,
                pp_rank=r if pp else 0,
                pp_size=n_ctx if pp else 1,
                clock=self.clock,
                dup_keep=self._dup_keep if dup else None,
                log=lambda m: None,
            )
            kv.cap = c.release_cap_slots()
            self.lb.register_ctx(r, c)
            self.wire.ctx[r] = c
            self.ctx.append(c)
            self.kv.append(kv)
        for g in range(n_gen):
            gc = core.KvRoundTripGenCore(
                self.cfg,
                self.lb,
                self.wire,
                instance_name="gen",
                instance_rank=g,
                reply_endpoint=f"gen-ep-{g}",
                tokens_per_block=TPB,
                close=lambda kvc: kvc.close(),
                clock=self.clock,
                log=lambda m: None,
            )
            self.lb.register_gen(g, gc)
            self.wire.gen[f"gen-ep-{g}"] = gc
            self.gen.append(gc)
        self.keep = {}  # rid -> ("dup", depth)

    # ---- callbacks ----
    def _dup_keep(self, rec):
        kind = self.keep.get(rec.rid)
        return rec.n_prompt_blocks if kind and kind[0] == "dup" else 0

    def _copy(self, rid, ctx_rank, gen_rank, view, dest):
        """The loopback copy: generation rank ``gen_rank`` writes its word of every destination block."""
        rec = self.ctx[ctx_rank].ledger.get(rid)
        if rec is None:
            return
        table = rec.gen_peers[gen_rank].fa_table
        gp = self.gen_pools[gen_rank]
        cp = self.kv[ctx_rank].pools[dest.level]
        for o, s in zip(dest.ordinals, dest.slots):
            cp.mem[s, gen_rank] = gp.mem[int(table[o]), ctx_rank]

    # ---- one executor iteration of every rank ----
    def finish_due_copies(self, p_late, late_steps):
        lb = self.lb
        with lb._lock:
            for x in lb._pending_copies:
                if x not in self.due:
                    late = self.rng.random() < p_late
                    self.due[x] = self.step_no + (
                        late_steps if late else int(self.rng.integers(0, 3))
                    )
            go = [x for x in lb._pending_copies if self.due[x] <= self.step_no]
            lb._pending_copies = [x for x in lb._pending_copies if self.due[x] > self.step_no]
        for x in go:
            self.due.pop(x, None)
            lb._finish_copy(*x)

    def pp_round(self):
        if not self.pp:
            return
        leader = self.ctx[0]
        decision = leader.pp_decision()
        for c in self.ctx[1:]:
            c.pp_apply(decision)
        for st, c in enumerate(self.ctx[1:], start=1):
            leader.pp_accept_report(st, c.pp_report())


class Req:
    def __init__(
        self, rid, uid, kind, n_blocks, n_prompt, start, decode, prefix_uid, prefix_blocks
    ):
        self.rid = rid
        self.uid = uid
        self.kind = kind
        self.n_blocks = n_blocks
        self.n_prompt = n_prompt
        self.start = start
        self.end = start + decode
        self.prefix_uid = prefix_uid
        self.prefix_blocks = prefix_blocks
        self.chains = {}
        self.caches = []
        self.release_at = start
        self.released = False
        self.freed = False
        self.gen_done = False
        self.tracked = False


KINDS = (
    ("normal", 40),
    ("early", 14),
    ("gen_cancel", 6),
    ("gen_error", 4),
    ("unverified", 3),
    ("ready_before_release", 6),
    ("not_sent", 3),
    ("peer_off", 2),
    ("gen_lost", 2),
    ("dup", 4),
)


class Soak:
    """The randomized driver: starts, advances and reaps requests, and checks the invariants."""

    def __init__(
        self,
        rig,
        rounds,
        max_blocks=20,
        p_sibling=0.0,
        p_late=0.02,
        room_off=0.0,
        outage=None,
        kinds=KINDS,
        p_gen_prefix=0.1,
        p_ctx_error=0.0,
        reset_every=0,
        gen_death=None,
    ):
        """The randomized mix of one deployment.

        ``p_sibling``: chance that a released request gets a sibling that shares a prefix of its chain.
        ``outage``: (probability per step, shortest, longest) of a run of steps without GPU room.

        ``p_gen_prefix``: share of requests whose generation side holds a cached prefix (no pages received for
        it). ``p_ctx_error``: chance per step that a copy in flight meets a context-side transport error.
        ``reset_every``: every so many steps, the context cores are reset while copies are in flight.
        ``gen_death``: (starts, stagger): once that many requests started, the generation server dies (every
        rank at once, mid-run): no new request starts, its records and pages are gone, its copies in flight fail,
        and context stage ``s`` learns that every generation rank is gone ``s * stagger`` steps later (each
        stage's own liveness clock).
        """
        self.rig = rig
        self.rounds = rounds
        self.max_blocks = max_blocks
        self.p_sibling = p_sibling
        self.p_late = p_late
        self.late_steps = int(self.rig.cfg.gen_deadline_ms / 1e3 / DT) + 5
        self.room_off = room_off
        self.outage = outage
        self.outage_left = 0
        self.p_gen_prefix = p_gen_prefix
        self.p_ctx_error = p_ctx_error
        self.reset_every = reset_every
        self.gen_death = gen_death
        self.gen_dead = False
        self.gone_at = {}
        self.death_active = 0
        self.ctx_errors = 0
        self.resets = 0
        self.reset_inflight = 0
        self.gen_prefixes = 0
        self.sib_held = set()
        self.sib_full = 0
        self.sib_short = 0
        names, weights = zip(*kinds)
        self.kind_names = names
        self.kind_p = np.asarray(weights, dtype=np.float64) / sum(weights)
        self.active = {}
        self.started = 0
        self.uid = 0
        self.sibs = {}  # request id -> (req, chain uid, blocks, deadline step)
        self.sib_ids = 1 << 40
        self.kind_counts = {}
        self.lost = 0
        self.untracked = 0
        self.closed_rids = set()
        self.baseline_deficit = None

    # ---- request life ----
    def _start(self):
        rig = self.rig
        rng = rig.rng
        kind = str(rng.choice(self.kind_names, p=self.kind_p))
        n_blocks = int(rng.integers(2, self.max_blocks + 1))
        n_prompt = n_blocks * TPB - int(rng.integers(0, TPB))
        decode = int(rng.integers(1, 30))
        prefix_uid, prefix_blocks = None, 0
        if rng.random() < 0.4:
            prefix_uid = -int(rng.integers(1, 9))
            prefix_blocks = -prefix_uid % 3 + 1  # 1..3 blocks, fixed per prefix
        self.uid += 1
        rid = self.uid
        req = Req(
            rid, self.uid, kind, n_blocks, n_prompt, rig.step_no, decode, prefix_uid, prefix_blocks
        )
        for kv in rig.kv:
            chain = kv.prefill(req.uid, rid, n_blocks, prefix_uid, prefix_blocks)
            if chain is None:
                for st, c in req.chains.items():
                    self._drop_chain(rig.kv[st], c)
                return False
            req.chains[kv.stage] = chain
        gen_prefix = 0
        if self.p_gen_prefix and rng.random() < self.p_gen_prefix:
            # The generation side had blocks [0, gen_prefix) cached: the receive filled no page for them.
            gen_prefix = int(rng.integers(1, n_blocks))
        tables = []
        for g, pool in enumerate(rig.gen_pools):
            pages = pool.alloc(n_blocks)
            if pages is None:
                for g2, cache in enumerate(req.caches):
                    cache.close()
                for st, c in req.chains.items():
                    self._drop_chain(rig.kv[st], c)
                return False
            for o, p in enumerate(pages):
                # The forward hand-off: the generation pages hold every stage's words of the block.
                pool.mem[p] = [_value(req.uid, o, st, g) for st in range(rig.n_ctx)]
            req.caches.append(GenCache(pool, pages))
            table = np.asarray(pages, dtype=np.int64)
            table[:gen_prefix] = -1
            tables.append(table)
        self.kind_counts[kind] = self.kind_counts.get(kind, 0) + 1
        floor = gen_prefix if kind not in ("not_sent", "peer_off") else 0
        if kind == "dup":
            rig.keep[rid] = ("dup", n_blocks)
            if rig.dup_on:
                floor = n_blocks
        if gen_prefix and kind not in ("not_sent", "peer_off"):
            self.gen_prefixes += 1
        for st, chain in req.chains.items():
            rig.kv[st].floors[chain.uid] = floor
        ctx_kvc = SimpleNamespace(chains=req.chains)
        for c in rig.ctx:
            c.ctx_plan(
                rid,
                ctx_kvc,
                n_prompt,
                gen_instance="gen",
                dup_keys=(1, 2, 3) if kind == "dup" else None,
            )
        if kind != "not_sent":
            round_trip_return = None if kind == "peer_off" else "loopback"
            peers = {
                g: F.gen_peer(g, tables[g], round_trip_return=round_trip_return)
                for g in range(rig.n_gen)
            }
            for c in rig.ctx:
                c.ctx_snapshot(rid, peers)
        if kind not in ("not_sent", "peer_off"):
            for g, gc in enumerate(rig.gen):
                gc.gen_track(rid, [F.ctx_peer(r) for r in range(rig.n_ctx)], n_prompt, tables[g])
                gc.gen_mark_verified(rid, kind != "unverified")
            req.tracked = True
        if kind == "ready_before_release":
            req.release_at = rig.step_no + 2
            req.end = rig.step_no + 1
        elif rng.random() < 0.15:
            req.release_at = rig.step_no + int(rng.integers(1, 3))
            req.end = max(req.end, req.release_at + 1)
        self.active[rid] = req
        self.started += 1
        return True

    def _drop_chain(self, kv, chain):
        kv.make_idle(chain)

    def _advance(self, req):
        rig = self.rig
        now = rig.step_no
        if not req.released and now >= req.release_at:
            req.released = True
            for c in rig.ctx:
                c.ctx_release(req.rid)
            if (
                self.p_sibling
                and rig.rng.random() < self.p_sibling
                and req.kind in ("normal", "early")
            ):
                k = int(rig.rng.integers(1, req.n_blocks + 1))
                self.sib_ids += 1
                self.sibs[self.sib_ids] = (
                    SimpleNamespace(py_request_id=self.sib_ids),
                    req.uid,
                    k,
                    now + 40,
                )
        if req.freed or self.gen_dead:
            return
        if not req.tracked:
            if now >= req.end:
                req.freed = True
                for cache in req.caches:
                    cache.close()
                req.gen_done = True
            return
        if req.kind == "early" and now == req.end - 1:
            for gc in rig.gen:
                gc.gen_early_ready(req.rid)
        if now < req.end:
            return
        if req.kind == "gen_lost":
            req.freed = True
            for gc, cache in zip(rig.gen, req.caches):
                gc.ledger.remove(req.rid)
                cache.close()
            self.lost += 1
            req.gen_done = True
            return
        reason = {"gen_cancel": "cancelled", "gen_error": "error"}.get(req.kind, "finished")
        req.freed = True
        for gc, cache in zip(rig.gen, req.caches):
            assert gc.gen_free(req.rid, cache, reason) is True

    def _reap(self, req):
        rig = self.rig
        if req.tracked and not req.gen_done:
            if all(c.closed for c in req.caches) or all(
                gc.ledger.get(req.rid) is None for gc in rig.gen
            ):
                req.gen_done = True
        if not req.gen_done or not req.released:
            return False
        if any(c.ledger.get(req.rid) is not None for c in rig.ctx):
            return False
        for st, chain in req.chains.items():
            rig.kv[st].floors.pop(chain.uid, None)
            rig.kv[st].make_idle(chain)
        rig.keep.pop(req.rid, None)
        del self.active[req.rid]
        return True

    # ---- siblings sharing a prefix of an away chain ----
    def _probe(self, req):
        _, uid, k, _ = self.sibs[req.py_request_id]
        chain = self.rig.kv[0].chains.get(uid)
        if chain is None or chain.handle is None:
            return (0, 0, -1, 0)
        h = chain.handle
        away = h.away_set if h.state == STATE_AWAY else set()
        # The radix walk: present blocks and away blocks count toward the virtual match, a block that left
        # (dropped after an abandon) ends it.
        n = 0
        while n < k and (n < chain.shared_end or n in chain.present or n in away):
            n += 1
        first = next((o for o in range(n) if o in away), -1)
        real = (first if first >= 0 else n) * TPB
        return (real, n * TPB, first, h.tag)

    def _admission(self):
        if not self.sibs and not self.rig.ctx[0].has_holds():
            return
        rig = self.rig
        c = rig.ctx[0]
        waiting = [s[0] for s in self.sibs.values()]
        held = c.admission(waiting, self._probe)
        self.sib_held |= {rid for rid in held if rid in self.sibs}
        for rid, (req, uid, k, deadline) in list(self.sibs.items()):
            if rid not in held or rig.step_no >= deadline:
                if rid in self.sib_held and rid not in held:
                    # Its hold ended: after a land the whole range it waited for is here, with the generation
                    # side's bytes; otherwise (the return dropped, or the hold timed out) it is still away.
                    self.sib_held.discard(rid)
                    real, virtual, _, _ = self._probe(req)
                    chain = rig.kv[0].chains.get(uid)
                    if chain is not None and real == virtual == k * TPB:
                        self.sib_full += 1
                        for o in range(chain.shared_end, k):
                            level, page = chain.present[o]
                            rig.kv[0].check_landed(chain, o, level, page)
                    else:
                        self.sib_short += 1
                self.sib_held.discard(rid)
                c.forget_request(rid)
                del self.sibs[rid]

    # ---- the iteration ----
    def step(self, start=True):
        rig = self.rig
        rig.step_no += 1
        rig.clock.t += DT
        if self.outage is not None:
            p, lo, hi = self.outage
            if self.outage_left > 0:
                self.outage_left -= 1
            elif rig.rng.random() < p:
                self.outage_left = int(rig.rng.integers(lo, hi + 1))
        if self.room_off or self.outage is not None:
            for kv in rig.kv:
                kv.room = self.outage_left == 0 and rig.rng.random() >= self.room_off
        if self.gen_death is not None and not self.gen_dead and self.started >= self.gen_death[0]:
            self._kill_gen()
        if start:
            while len(self.active) < CONC and self.started < self.rounds:
                if not self._start():
                    break
        for req in list(self.active.values()):
            self._advance(req)
        rig.lb.pump()
        self._ctx_errors(start)
        if self.gen_dead:
            self._gen_gone_step()
        rig.finish_due_copies(self.p_late, self.late_steps)
        rig.lb.pump()
        # Here some copies have reported DONE / FAILED and are not polled yet while others are still running.
        self._ctx_reset(start)
        rig.pp_round()
        for c in rig.ctx:
            c.ctx_step()
        rig.lb.pump()
        self._admission()
        if not self.gen_dead:
            for gc in rig.gen:
                for rid in gc.gen_step():
                    self.closed_rids.add((gc.instance_rank, rid))
        for req in list(self.active.values()):
            self._reap(req)

    # ---- the generation server dies ----
    def _kill_gen(self):
        """Every generation rank dies at once: nothing it held survives, nothing new starts."""
        rig = self.rig
        self.gen_dead = True
        self.rounds = self.started
        self.death_active = len(self.active)
        for g, gc in enumerate(rig.gen):
            rig.lb._gen.pop(g, None)
            rig.wire.gen.pop(f"gen-ep-{g}", None)
            for rec in gc.ledger.records():
                gc.ledger.remove(rec.rid)
        for req in self.active.values():
            for cache in req.caches:
                if not cache.closed:
                    cache.close()
            req.freed = True
            req.gen_done = True
        _, stagger = self.gen_death
        self.gone_at = {st: rig.step_no + st * stagger for st in range(rig.n_ctx)}

    def _gen_gone_step(self):
        """A dead writer's copy fails; each context stage learns of the death on its own step."""
        rig = self.rig
        lb = rig.lb
        with lb._lock:
            dead, lb._pending_copies = lb._pending_copies, []
        saved, lb._fail_copy_every = lb._fail_copy_every, 1
        try:
            for x in dead:
                rig.due.pop(x, None)
                lb._finish_copy(*x)
        finally:
            lb._fail_copy_every = saved
        for st, at in self.gone_at.items():
            if rig.step_no == at:
                for g in range(rig.n_gen):
                    rig.ctx[st].ctx_peer_gone("gen", g, "silent")

    def _pending_rids(self):
        with self.rig.lb._lock:
            return sorted({(ctx_rank, rid) for ctx_rank, _, rid in self.rig.lb._pending_copies})

    def _ctx_errors(self, live):
        """A context-side transport error on a request whose return copy is in flight."""
        rig = self.rig
        if live and self.p_ctx_error:
            for ctx_rank, rid in self._pending_rids():
                if rig.rng.random() < self.p_ctx_error:
                    rig.ctx[ctx_rank].ctx_transport_error(rid, "soak_ctx_error")
                    self.ctx_errors += 1

    def _ctx_reset(self, live):
        """A reset of every context core (the executor clearing its reuse state) while copies are in flight."""
        rig = self.rig
        if live and self.reset_every and rig.step_no % self.reset_every == 0:
            pending = self._pending_rids()
            if pending:
                self.resets += 1
                self.reset_inflight += len(pending)
                for c in rig.ctx:
                    c.reset()

    def check(self):
        for kv in self.rig.kv:
            assert not kv.errors, kv.errors[:5]
            kv.check_pages()
            for chain in kv.chains.values():
                if chain.handle is None or chain.handle.state != STATE_AWAY:
                    kv.check_windows(chain)
        for g, pool in enumerate(self.rig.gen_pools):
            owned = list(pool.free)
            for req in self.active.values():
                if len(req.caches) > g and not req.caches[g].closed:
                    owned += req.caches[g].pages
            assert len(owned) == pool.n and len(set(owned)) == pool.n, (pool.name, len(owned))

    def quiet(self):
        rig = self.rig
        if self.active or self.sibs:
            return False
        if any(len(c.ledger) or c._orphans or c.has_holds() for c in rig.ctx):
            return False
        lb = rig.lb
        if lb._returns or lb._waiting or lb._pending_copies or lb._work or lb._busy:
            return False
        return all(len(gc.ledger) == 0 for gc in rig.gen)

    def run(self):
        rig = self.rig
        t0 = time.perf_counter()
        self.step(start=False)
        self.baseline_deficit = [c.reserve_deficit_slots() for c in rig.ctx]
        while self.started < self.rounds:
            self.step()
            if rig.step_no % CHECK_EVERY == 0:
                self.check()
        for kv in rig.kv:
            kv.room = True
        self.room_off = 0.0
        self.outage = None
        self.outage_left = 0
        self.drain_steps = 0
        for _ in range(20000):
            if self.quiet():
                break
            self.step(start=False)
            self.drain_steps += 1
        else:
            pytest.fail(
                f"no drain: {len(self.active)} active, ledgers {[len(c.ledger) for c in rig.ctx]}"
            )
        for _ in range(3):
            self.step(start=False)
        self.check()
        self.drained_checks()
        return time.perf_counter() - t0

    def drained_checks(self):
        rig = self.rig
        for st, (c, kv) in enumerate(zip(rig.ctx, rig.kv)):
            s = c.stats
            assert len(c.ledger) == 0 and not c._orphans
            assert not c._done and not c._failed and not c._wait_dest
            assert not c._holds
            assert not c._pp_release_in and not c._group
            assert c._worker_used == 0 and not c._worker_dests and c._follower_gpu_used == 0
            assert not c._follower_dests
            assert not kv.live_dests and kv.reserve.granted == 0, (
                len(kv.live_dests),
                kv.reserve.granted,
            )
            assert c.reserve_deficit_slots() == self.baseline_deficit[st], (
                c.reserve_deficit_slots(),
                self.baseline_deficit[st],
            )
            for chain in kv.chains.values():
                assert chain.handle is None or chain.handle.state not in (
                    STATE_PLANNED,
                    STATE_AWAY,
                ), (
                    f"stage {st}: chain {chain.uid} rid {chain.rid} handle state {chain.handle.state}"
                )
                kv.check_chain_content(chain)
            assert not kv.errors, kv.errors[:5]
            # Every plan ended in exactly one outcome.
            cancelled = sum(v for k, v in s.items() if k.startswith("cancelled_"))
            outcomes = (
                s["returns_landed"]
                + s["returns_partial"]
                + s["dropped_orphan"]
                + s["returns_dropped"]
                + cancelled
                + s["released_none"]
            )
            assert s["plans"] == self.started == outcomes, (
                st,
                s["plans"],
                self.started,
                outcomes,
                dict(s),
            )
            # A drained soak leaves no orphan and no record behind, and no transport report came for a
            # destination the reuse timer had already given back.
            assert s["orphans_at_exit"] == 0 and s["reports_after_timer"] == 0, dict(s)
            assert " records=0 " in c.summary_line("drained")
            # A self-check of the fake's own LRU (the product does not decide it here).
            assert kv.max_chains <= CONC + IDLE_CHAINS + 1, kv.max_chains
            assert len(kv.chains) <= IDLE_CHAINS
        tracked = (
            self.started - self.kind_counts.get("not_sent", 0) - self.kind_counts.get("peer_off", 0)
        )
        if self.gen_dead:
            # The generation server is gone: its ledgers went with it and it drains nothing.
            assert all(len(gc.ledger) == 0 for gc in rig.gen)
            assert rig.lb.ack_while_pending == 0, rig.lb.ack_while_pending
            for c in rig.ctx:
                c.shutdown()
                assert c.stats["orphans_at_exit"] == 0 and c.stats["exit_wait_ms"] == 0
                assert len(c.ledger) == 0 and " records=0 " in c.summary_line("final")
            return
        for gc in rig.gen:
            s = gc.stats
            assert len(gc.ledger) == 0
            assert s["tracked"] == tracked
            # No generation record stayed open past the reuse bound (an error that must stay 0).
            assert s["unexpected_quarantine"] == 0, s["unexpected_quarantine"]
            assert s["closed"] + self.lost == tracked, (s["closed"], self.lost, tracked)
        # No context rank answered a writer whose copy still ran (an error that must stay 0).
        assert rig.lb.ack_while_pending == 0, rig.lb.ack_while_pending
        # The graceful exit of the drained soak: GEN drain, then CTX shutdown; nothing is waited for or left.
        for gc in rig.gen:
            gc.drain()
            assert gc.stats["drain_aborts"] == 0 and gc.stats["drain_inflight"] == 0
        for c in rig.ctx:
            c.shutdown()
            assert c.stats["orphans_at_exit"] == 0 and c.stats["exit_wait_ms"] == 0
            assert len(c.ledger) == 0 and " records=0 " in c.summary_line("final")


def _report(name, soak, secs):
    rig = soak.rig
    s = rig.ctx[0].stats
    keys = (
        "plans",
        "released_reqs",
        "returns_landed",
        "returns_partial",
        "returns_dropped",
        "dropped_ttl",
        "dropped_gen_dropped",
        "dropped_no_dest",
        "dropped_aborted",
        "dropped_copy_failed",
        "cancelled_ready_before_release",
        "cancelled_too_big",
        "cancelled_dup_waiting",
        "holds_return",
        "holds_expired",
        "dest_wait_started",
        "dest_wait_expired",
        "worker_allocs",
        "orphans_settled",
        "orphaned_dests",
        "transport_errors",
        "dropped_reset",
        "dropped_soak_ctx_error",
        "fa_room_gpu",
        "release_kept_gen_prefix_blocks",
    )
    line = " ".join(f"{k}={s[k]}" for k in keys if s[k])
    print(
        f"\n[kv-round-trip-soak] {name}: rounds={soak.started} steps={rig.step_no} secs={secs:.1f} "
        f"kinds={soak.kind_counts} lost={soak.lost} evictions={rig.kv[0].evictions} "
        f"max_chains={rig.kv[0].max_chains} resets={soak.resets} ctx_errors={soak.ctx_errors} "
        f"reset_inflight={soak.reset_inflight} gen_prefixes={soak.gen_prefixes} "
        f"partial_takes={rig.kv[0].reserve.partial_takes} sib_full={soak.sib_full} "
        f"sib_short={soak.sib_short}\n[kv-round-trip-soak] {name}: {line}"
    )
    return s


def _reached(stats, *keys):
    """Each path a deployment is built for was reached (only at a full-size soak)."""
    if ROUNDS < 5000:
        return
    missing = [k for k in keys if not stats[k]]
    assert not missing, f"never reached: {missing}"


def test_soak_single_rank():
    """One context rank, two generation writers, return holds, cancels during a return.

    Requests sharing an away prefix wait for the chain's return or miss it; GPU outages leave returns without
    a destination; transport errors and resets on the context side while copies are in flight; destinations
    missing an ordinal (partial).
    """
    rig = Rig(
        seed=44,
        n_ctx=1,
        n_gen=2,
        pp=False,
        config_kwargs=dict(
            reserve_mb=1,
            return_hold_gain_tokens=TPB,
            hold_iters=4,
            away_ttl_s=3,
            gen_deadline_ms=400,
            copy_bound_s=4.0,
            reuse_margin_s=6.0,
        ),
        fail_copy_every=97,
        dup=True,
        partial_every=89,
    )
    soak = Soak(
        rig, ROUNDS, p_sibling=0.35, outage=(0.02, 3, 15), p_ctx_error=0.01, reset_every=1499
    )
    secs = soak.run()
    s = _report("single", soak, secs)
    assert s["returns_landed"] > 0 and s["returns_dropped"] > 0 and s["holds_return"] > 0
    _reached(
        s,
        "dropped_ttl",
        "cancelled_ready_before_release",
        "cancelled_dup_waiting",
        "cancelled_too_big",
        "release_kept_gen_prefix_blocks",
        "dropped_aborted",
        "dropped_copy_failed",
        "dropped_no_dest",
        "returns_partial",
        "transport_errors",
        "dropped_soak_ctx_error",
        "dropped_reset",
        "orphaned_dests",
        "away_miss_tokens",
    )
    if ROUNDS >= 5000:
        assert soak.resets > 0 and soak.sib_full > 0, (soak.resets, soak.sib_full)


def test_soak_dest_ladder():
    """One context rank with a small reserve and the destination ladder.

    Bounded destination wait (served and expired), FA-room rung, worker budget, and GPU room that comes and
    goes in single steps and in outages; transport errors during a return.
    """
    rig = Rig(
        seed=4401,
        n_ctx=1,
        n_gen=1,
        pp=False,
        config_kwargs=dict(
            reserve_mb=1,
            dest_wait_ms=200,
            fa_room_rung=True,
            worker_alloc=True,
            worker_alloc_mb=1,
            away_ttl_s=3,
            # Above DEST_WAIT_COPY_MARGIN_MS: a wait is capped that long before the generation deadline.
            gen_deadline_ms=1000,
            copy_bound_s=4.0,
            reuse_margin_s=6.0,
        ),
        fail_copy_every=131,
    )
    # No dup keep callback in this deployment: that kind would act as a normal request.
    kinds = tuple(k for k in KINDS if k[0] != "dup")
    soak = Soak(
        rig,
        ROUNDS,
        max_blocks=16,
        room_off=0.3,
        outage=(0.03, 5, 40),
        kinds=kinds,
        p_ctx_error=0.01,
    )
    secs = soak.run()
    s = _report("dest-ladder", soak, secs)
    assert s["returns_landed"] > 0
    _reached(
        s,
        "dest_wait_started",
        "dest_wait_expired",
        "fa_room_gpu",
        "worker_allocs",
        "dropped_soak_ctx_error",
    )


def test_soak_pp2():
    """A two-stage pipeline context server with lagged release decisions, two generation writers.

    The follower's returns reach its GPU budget; both stages are reset while copies are in flight, and a
    transport error hits one stage of a return in flight.
    """
    rig = Rig(
        seed=4402,
        n_ctx=2,
        n_gen=2,
        pp=True,
        config_kwargs=dict(
            reserve_mb=1,
            follower_gpu_mb=1,
            away_ttl_s=3,
            gen_deadline_ms=400,
            copy_bound_s=4.0,
            reuse_margin_s=6.0,
        ),
        fail_copy_every=113,
        dup=True,
    )
    soak = Soak(rig, ROUNDS, p_ctx_error=0.005, reset_every=1999)
    secs = soak.run()
    s = _report("pp2", soak, secs)
    f = rig.ctx[1].stats
    assert s["returns_landed"] > 0 and f["returns_landed"] > 0
    _reached(s, "cancelled_dup_waiting", "dropped_reset")
    _reached(f, "dropped_no_dest", "dropped_reset")
    if ROUNDS >= 5000:
        assert soak.resets > 0 and soak.ctx_errors > 0


def test_soak_pp4_gen_death():
    """A four-stage pipeline context server loses its whole generation server mid-run.

    The lagged release decisions run as for ``test_soak_pp2``. The GEN process is killed: its records and
    pages are gone, its copies in flight fail, and the four stages learn of it on different steps. Every record
    on every stage still ends in exactly one outcome within the away TTL plus the reuse bound, every
    destination and budget charge comes back, and the admission deficit is back at its start value on every
    stage.
    """
    stagger = 7
    cfg = dict(
        reserve_mb=1,
        follower_gpu_mb=1,
        away_ttl_s=3,
        gen_deadline_ms=400,
        copy_bound_s=4.0,
        reuse_margin_s=6.0,
    )
    rig = Rig(
        seed=4404, n_ctx=4, n_gen=2, pp=True, config_kwargs=cfg, fail_copy_every=113, dup=True
    )
    soak = Soak(rig, ROUNDS, p_ctx_error=0.005, gen_death=(max(CONC, ROUNDS // 2), stagger))
    secs = soak.run()
    _report("pp4-gen-death", soak, secs)
    assert soak.gen_dead and soak.death_active > 0
    bound_s = cfg["away_ttl_s"] + cfg["reuse_margin_s"] + cfg["copy_bound_s"]
    assert soak.drain_steps <= int(bound_s / DT) + stagger * rig.n_ctx + 50, soak.drain_steps
    for st, c in enumerate(rig.ctx):
        assert c.stats["peer_gone_silent"] == rig.n_gen, (st, dict(c.stats))
        assert c.stats["gen_gone_records"] > 0, (st, dict(c.stats))
