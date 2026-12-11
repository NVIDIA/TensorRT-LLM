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
"""CPU fakes of the KVCacheManagerV2 surface the KV round trip core drives, and a loader for the kv_round_trip package.

The kv_round_trip package uses relative imports only, so it is importable either as part of tensorrt_llm or, without
torch and the native bindings, as a top-level package from its own directory.
"""

import importlib
import os
import sys
from types import SimpleNamespace
from typing import Dict, List

import numpy as np


def load_kv_round_trip():
    try:
        return importlib.import_module("tensorrt_llm._torch.disaggregation.native.kv_round_trip")
    except (ImportError, OSError):
        # No importable tensorrt_llm here (no native bindings): load the package from its directory.
        here = os.path.dirname(os.path.abspath(__file__))
        native = os.path.join(
            here, "..", "..", "..", "..", "tensorrt_llm", "_torch", "disaggregation", "native"
        )
        sys.path.insert(0, os.path.abspath(native))
        try:
            return importlib.import_module("kv_round_trip")
        finally:
            sys.path.pop(0)


ROUND_TRIP_PKG = load_kv_round_trip()
config = importlib.import_module(ROUND_TRIP_PKG.__name__ + ".config")
records = importlib.import_module(ROUND_TRIP_PKG.__name__ + ".records")
transport = importlib.import_module(ROUND_TRIP_PKG.__name__ + ".transport")
core = importlib.import_module(ROUND_TRIP_PKG.__name__ + ".core")


def round_trip_module(name: str):
    """A module of the kv_round_trip package, loaded the same way as the package itself."""
    return importlib.import_module(ROUND_TRIP_PKG.__name__ + "." + name)


class FakeDest:
    def __init__(self, ordinals, level=0, from_reserve=True, slots=None):
        self.ordinals = [int(o) for o in ordinals]
        self.level = level
        self.from_reserve = from_reserve
        self.slots = list(slots) if slots is not None else []
        self.num_slots = len(self.ordinals)
        self.consumed = False


class FakeReserve:
    """Free list of slot ids; mirrors the owned / granted accounting of ReturnSlotReserve.

    It has no ``quarantine``: KV round trip never quarantines a destination, so a call would fail the test.
    """

    def __init__(self, target: int, pool: "FakePool"):
        self.target = target
        self.pool = pool
        self.free: List[int] = []
        self.granted = 0
        self.takes = 0
        self.take_misses = 0
        self.refills: List[int] = []

    @property
    def owned(self):
        return len(self.free) + self.granted

    @property
    def deficit(self):
        return max(0, self.target - self.owned)

    def feed(self, slot):
        if self.owned < self.target:
            self.free.append(slot)
            return True
        return False

    def take(self, ordinals, require_ready, prefer_runs):
        n = len(ordinals)
        if n > len(self.free):
            self.take_misses += 1
            return None
        if prefer_runs:
            self.free.sort(reverse=True)
        slots = [self.free.pop() for _ in range(n)]
        self.granted += n
        self.takes += 1
        return FakeDest(ordinals, 0, True, slots)

    def give_back(self, dest):
        if dest.from_reserve:
            self.free.extend(dest.slots)
            self.granted -= len(dest.slots)
        else:
            self.pool.release(dest.slots)
        dest.slots, dest.num_slots = [], 0

    def note_landed(self, n):
        self.granted -= n

    def refill(self):
        need = self.target - self.owned
        if need > 0:
            got = self.pool.alloc(need, partial=True)
            self.free.extend(got)
            self.refills.append(len(got))
            return len(got)
        if need < 0:
            n = min(-need, len(self.free))
            self.pool.release([self.free.pop() for _ in range(n)])
            return -n
        return 0

    def stats(self):
        return {"owned": self.owned, "free": len(self.free), "take_misses": self.take_misses}


class FakePool:
    def __init__(self, n: int, level: int = 0):
        self.level = level
        self.free = list(range(n))[::-1]

    def alloc(self, n, partial=False):
        if n > len(self.free):
            if not partial:
                return None
            n = len(self.free)
        return [self.free.pop() for _ in range(n)]

    def release(self, slots):
        self.free.extend(slots)


class FakeHandle:
    """A committed chain of ``n`` blocks; blocks below ``kept_below`` are kept (shared / held)."""

    def __init__(self, kv: "FakeKv", n: int, tag: int, kept_below: int = 0):
        self.kv = kv
        self.n = n
        self.tag = tag
        self.kept_below = kept_below
        self.state = 0
        self.away_set: set = set()
        self.landed: Dict[int, int] = {}
        self.on_away = None  # test hook: called inside away()
        self.calls: List[str] = []

    @property
    def num_blocks(self):
        return self.n

    def away(self, min_ordinal, end_ordinal, reserve, relax):
        self.calls.append(f"away({min_ordinal},{end_ordinal})")
        if self.on_away is not None:
            self.on_away()
        assert self.state == 0
        end = self.n if end_ordinal < 0 else min(end_ordinal, self.n)
        beg = max(self.kept_below, min_ordinal)
        ords = list(range(beg, end))
        to_reserve = 0
        for _ in ords:
            sid = self.kv.next_slot()  # the released page's slot
            if reserve is not None and reserve.feed(sid):
                to_reserve += 1
            else:
                self.kv.gpu.release([sid])
        self.away_set = set(ords)
        self.state = 1 if ords else 4
        return {
            "plan_blocks": self.n,
            "first_away_ordinal": ords[0] if ords else -1,
            "away_blocks": len(ords),
            "away_pages_by_level": (len(ords), 0, 0, 0),
            "slots_to_reserve": to_reserve,
            "kept_shared_blocks": 1 if self.kept_below else 0,
            "kept_held_blocks": 0,
            "kept_missing_blocks": 0,
            "ignored_partial_leaf_siblings": 0,
        }

    def away_ordinals(self):
        return sorted(self.away_set)

    def prepare_return(self, level, ordinals):
        pool = self.kv.gpu if level == 0 else self.kv.host
        if pool is None:
            raise RuntimeError("no such cache level")
        slots = pool.alloc(len(ordinals))
        if slots is None:
            return None
        return FakeDest(ordinals, level, False, slots)

    def land(self, dest, copy_stream, lbv, reserve):
        landed = 0
        back = []
        for o, s in zip(dest.ordinals, dest.slots):
            if o in self.away_set:
                self.away_set.discard(o)
                self.landed[o] = dest.level
                landed += 1
            else:
                back.append(s)
        if dest.from_reserve and reserve is not None:
            reserve.note_landed(landed)
            reserve.free.extend(back)
            reserve.granted -= len(back)
        dest.slots, dest.num_slots, dest.consumed = [], 0, True
        if not self.away_set:
            self.state = 2
        return {"landed": landed, "still_away": len(self.away_set), "skipped_not_away": len(back)}

    def abandon(self):
        n = len(self.away_set)
        self.away_set.clear()
        self.state = 3
        return n

    def release(self):
        assert self.state == 0
        self.state = 4

    def plan_chain_demote(self, from_block):
        return ("demote", from_block)

    def touch(self, from_ordinal, end_ordinal):
        self.calls.append(f"touch({from_ordinal},{end_ordinal})")
        if self.state == 4:
            return {"plan_blocks": 0, "touched_pages": 0, "refreshed_pages": 0}
        end = self.n if end_ordinal < 0 else min(end_ordinal, self.n)
        present = [o for o in range(max(from_ordinal, 0), end) if o not in self.away_set]
        return {"plan_blocks": self.n, "touched_pages": len(present), "refreshed_pages": self.n}


class FakeKv:
    def __init__(
        self, tokens_per_block=32, gpu_slots=10000, host_slots=10000, reserve_target=64, room=True
    ):
        self.tokens_per_block = tokens_per_block
        self.gpu = FakePool(gpu_slots)
        self.host = FakePool(host_slots, 1) if host_slots else None
        self.reserve = FakeReserve(reserve_target, self.gpu)
        self.room = room
        self.slot_bytes = 256 << 10
        self.handles: Dict[int, FakeHandle] = {}
        self._slot = 1 << 20
        self.kept_below = 0
        self.probe_result = None

    def next_slot(self):
        self._slot += 1
        return self._slot

    def plan(self, kv_cache, tag):
        h = FakeHandle(self, kv_cache.n_blocks, tag, kept_below=self.kept_below)
        self.handles[tag] = h
        return h

    def has_room_for_context_tokens(self, n):
        return self.room

    def probe_away(self, req):
        return self.probe_result(req)


class Wire:
    """In-process wire: generation -> context by context instance rank, context -> generation by endpoint."""

    def __init__(self):
        self.ctx: Dict[int, object] = {}
        self.gen: Dict[str, object] = {}
        self.sent: List[tuple] = []
        self.hold_fenced = False
        self.held: List[tuple] = []

    def gen_to_ctx(self, peer, msg_type, payload):
        self.sent.append(("g2c", peer.instance_rank, msg_type))
        c = self.ctx.get(peer.instance_rank)
        if c is not None:
            c.on_message(msg_type, payload)

    def ctx_to_gen(self, endpoint, msg_type, payload):
        self.sent.append(("c2g", endpoint, msg_type))
        if self.hold_fenced and msg_type == records.MSG_FENCED:
            self.held.append((endpoint, msg_type, payload))
            return
        g = self.gen.get(endpoint)
        if g is not None:
            g.on_message(msg_type, payload)


# The unit-test baseline: ``KvRoundTripConfig`` defaults to the tuned values (every feature on), and the unit tests
# start from the features off and turn on the ones each test is about (``test_kv_round_trip_config.py`` pins the
# defaults themselves).
UNIT_BASE = dict(
    log_s=0,
    worker_alloc=False,
    worker_alloc_mb=2048,
    dest_wait_ms=0,
    fa_room_rung=False,
    group_drop=False,
    probe_budget_us=0,
    keep_away_tail=(),
    early_return_iters=0,
    gen_deadline_ms=2000,
)


def cfg(**kw):
    base = dict(UNIT_BASE)
    base.update(kw)
    return config.KvRoundTripConfig(**base)


def gen_peer(rank, table, endpoint=None, round_trip_return="loopback"):
    return records.GenPeer(
        instance_name="gen",
        instance_rank=rank,
        endpoint=endpoint or f"gen-ep-{rank}",
        fa_table=np.asarray(table, dtype=np.int64),
        fa_digest=records.table_digest(table),
        round_trip_return=round_trip_return,
    )


def ctx_peer(rank):
    return records.CtxPeer(instance_name="ctx", instance_rank=rank, endpoint=f"ctx-ep-{rank}")


def kv_cache(n_blocks):
    return SimpleNamespace(n_blocks=n_blocks, closed=False)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        """The shutdown waits of the cores: time passes, nothing else happens."""
        self.t += s


def close_fn(kvc):
    kvc.closed = True


def make_pair(
    n_ctx=1,
    n_gen=1,
    *,
    pp=False,
    tp_allgather=None,
    loopback_kwargs=None,
    kv_kwargs=None,
    config_kwargs=None,
    clock=None,
):
    """Context and generation cores joined by one loopback transport and one in-process wire.

    Context ranks are 0..n_ctx-1 (a pipeline when ``pp``), generation ranks 0..n_gen-1.
    """
    c = cfg(return_path="loopback", **(config_kwargs or {}))
    lb = transport.LoopbackTransport(**(loopback_kwargs or {}))
    wire = Wire()
    clock = clock or Clock()
    sleep = getattr(clock, "sleep", None) or (lambda s: None)
    ctxs, gens, kvs = [], [], []
    for r in range(n_ctx):
        kv = FakeKv(**(kv_kwargs or {}))
        cc = core.KvRoundTripCtxCore(
            c,
            kv,
            lb.view(r),
            wire,
            instance_name="ctx",
            instance_rank=r,
            pp_rank=r if pp else 0,
            pp_size=n_ctx if pp else 1,
            tp_size=1 if (pp or tp_allgather is None) else n_ctx,
            tp_allgather=tp_allgather(r) if tp_allgather else None,
            clock=clock,
            sleep=sleep,
            log=lambda m: None,
        )
        lb.register_ctx(r, cc)
        wire.ctx[r] = cc
        ctxs.append(cc)
        kvs.append(kv)
    for g in range(n_gen):
        gc = core.KvRoundTripGenCore(
            c,
            lb,
            wire,
            instance_name="gen",
            instance_rank=g,
            reply_endpoint=f"gen-ep-{g}",
            tokens_per_block=32,
            close=close_fn,
            clock=clock,
            sleep=sleep,
            log=lambda m: None,
        )
        lb.register_gen(g, gc)
        wire.gen[f"gen-ep-{g}"] = gc
        gens.append(gc)
    return SimpleNamespace(cfg=c, lb=lb, wire=wire, ctx=ctxs, gen=gens, kv=kvs, clock=clock)


# The hand-off of ``start_handoff``: 6 blocks of 32 tokens, the last one partial; the generation table is
# ``arange(HANDOFF_BLOCKS) + HANDOFF_BASE_PAGE``.
HANDOFF_BLOCKS = 6
HANDOFF_PROMPT = 32 * HANDOFF_BLOCKS - 5
HANDOFF_BASE_PAGE = 100


def start_handoff(p, rid=7, verified=True):
    """Plan, snapshot and release on every context rank; track and verify on every generation rank.

    On a pipeline the first rank's release decision is applied by every follower. Returns the generation
    caches.
    """
    table = np.arange(HANDOFF_BLOCKS, dtype=np.int64) + HANDOFF_BASE_PAGE
    caches = []
    for c in p.ctx:
        c.ctx_plan(rid, kv_cache(HANDOFF_BLOCKS), HANDOFF_PROMPT, gen_instance="gen")
        c.ctx_snapshot(rid, {g: gen_peer(g, table) for g in range(len(p.gen))})
    for g in p.gen:
        g.gen_track(rid, [ctx_peer(r) for r in range(len(p.ctx))], HANDOFF_PROMPT, table)
        g.gen_mark_verified(rid, verified)
        caches.append(kv_cache(HANDOFF_BLOCKS))
    for c in p.ctx:
        c.ctx_release(rid)
    if len(p.ctx) > 1 and p.ctx[0].is_pp_leader:
        decision = p.ctx[0].pp_decision()
        for f in p.ctx[1:]:
            f.pp_apply(decision)
        pp_exchange(p)
    return caches


def pp_exchange(p):
    """One lagged-consensus exchange: every follower reports, the first rank decides, followers apply."""
    leader = p.ctx[0]
    for f in p.ctx[1:]:
        leader.pp_accept_report(f.pp_rank, f.pp_report())
    decision = leader.pp_decision()
    for f in p.ctx[1:]:
        f.pp_apply(decision)
