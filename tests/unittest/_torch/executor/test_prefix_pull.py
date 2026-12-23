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
"""CPU tests of the cross-instance prefix pull (``prefix_pull.py``).

A simulated world runs an owner and a reader context instance of two ranks each. Every rank has
its own service, a fake cache (refcounted committed blocks, three pool groups: full attention,
SWA window, shared draft KV) and a fake transfer fabric that moves page contents from owner to
reader pages with configurable latency and faults. Ranks of one instance tick in threads that
meet at a real barrier-based allgather, so the decisions are exercised exactly as on GPUs.

The fabric is the torn-access detector: it asserts that the owner still holds every source page
and the reader still holds every destination page when a write lands.
"""

import dataclasses
import hashlib
import random
import threading
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Dict, List, Optional

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import prefix_pull as px

pytestmark = pytest.mark.cpu_only

TPB = 4
GROUPS = ("full", "swa", "draft")


def _key(tokens, salt) -> str:
    h = hashlib.sha256(np.asarray(tokens, dtype=np.int32).tobytes())
    h.update(str(salt).encode())
    return h.hexdigest()


def _content(owner_tag: str, key: str, group: str) -> str:
    return hashlib.sha256(f"{owner_tag}|{key}|{group}".encode()).hexdigest()


class FakeKV:
    """One rank's cache: committed blocks keyed by chain hash, held by reference count."""

    def __init__(self, tag: str):
        self.tag = tag
        self.committed: Dict[str, Dict[str, str]] = {}  # key -> group -> page content
        self.refs: Dict[str, int] = {}
        self.demoted: set = set()
        self.dest_pages: Dict[int, Dict[int, Dict[str, Optional[str]]]] = {}  # pull -> blk -> grp
        self.log: List[tuple] = []
        self.full = False

    def seed(self, tokens, salt, depth):
        for k in range(1, depth // TPB + 1):
            key = _key(tokens[: k * TPB], salt)
            self.committed[key] = {g: _content(self.tag, key, g) for g in GROUPS}

    def probe(self, tokens, salt) -> int:
        depth = 0
        for k in range(1, len(tokens) // TPB + 1):
            if _key(tokens[: k * TPB], salt) not in self.committed:
                break
            depth = k * TPB
        return depth

    # owner
    def claim(self, pid, tokens, salt):
        depth = self.probe(tokens[:-1], salt)
        self.log.append(("claim", pid))
        if depth == 0:
            return None, 0
        keys = [_key(tokens[: k * TPB], salt) for k in range(1, depth // TPB + 1)]
        for key in keys:
            self.refs[key] = self.refs.get(key, 0) + 1
        return SimpleNamespace(pid=pid, keys=keys, tokens=tokens, salt=salt), depth

    def holds(self, handle) -> bool:
        return all(self.refs.get(k, 0) > 0 for k in handle.keys)

    def release(self, handle, demote):
        self.log.append(("release", handle.pid))
        for key in handle.keys:
            self.refs[key] -= 1
            assert self.refs[key] >= 0
        if not demote:
            return 0, 0
        planned = len(handle.keys)
        demoted = 0
        for key in handle.keys:
            if self.refs[key] == 0:
                self.demoted.add(key)
                demoted += 1
        return planned, demoted

    # reader
    def allocate(self, pid, tokens, salt, m):
        self.log.append(("alloc", pid))
        if self.full:
            return None
        local = self.probe(tokens[: m - 1], salt) // TPB
        self.dest_pages[pid] = {b: {g: None for g in GROUPS} for b in range(local, m // TPB)}
        return SimpleNamespace(pid=pid, tokens=tokens[:m], salt=salt, local=local, m=m)

    def commit(self, handle) -> int:
        self.log.append(("commit", handle.pid))
        pages = self.dest_pages[handle.pid]
        for b, groups in pages.items():
            assert all(v is not None for v in groups.values()), "commit of an unwritten page"
            key = _key(handle.tokens[: (b + 1) * TPB], handle.salt)
            self.committed[key] = dict(groups)
        return handle.m

    def free(self, handle):
        self.log.append(("free", handle.pid))
        del self.dest_pages[handle.pid]


@dataclass
class Export:
    pid: int
    kv: FakeKV
    handle: object
    tokens_m: int
    published: bool = True
    cancelled: bool = False
    done: bool = False
    failed: bool = False
    dest_known: bool = False


@dataclass
class Import:
    pid: int
    kv: FakeKV
    handle: object
    published: bool = True
    cancelled: bool = False
    done: bool = False
    failed: bool = False
    verified: bool = False


@dataclass
class Fabric:
    rng: random.Random
    max_write_steps: int = 3
    unverified_ranks: set = field(default_factory=set)  # (pid, rank) whose write is unattested
    exports: Dict[tuple, Export] = field(default_factory=dict)
    imports: Dict[tuple, Import] = field(default_factory=dict)
    in_flight: Dict[tuple, tuple] = field(default_factory=dict)  # key -> (steps, export, import)
    pre_cancel: set = field(default_factory=set)
    blocks_moved: int = 0
    torn: List[str] = field(default_factory=list)

    def progress(self):
        # A write in flight lands whatever either side did meanwhile (DMA cannot be recalled).
        for key, (steps, exp, imp) in list(self.in_flight.items()):
            if steps > 1:
                self.in_flight[key] = (steps - 1, exp, imp)
                continue
            del self.in_flight[key]
            self._land(exp, imp, key[1])
        for (pid, rank), imp in list(self.imports.items()):
            exp = self.exports.get((pid, rank))
            key = (pid, rank)
            if exp is None or key in self.in_flight:
                continue
            exp.dest_known = True
            if exp.done or exp.failed or imp.done or imp.failed:
                continue
            if exp.cancelled or imp.cancelled:
                exp.failed = imp.failed = True
                continue
            self.in_flight[key] = (self.rng.randint(1, self.max_write_steps), exp, imp)

    def _land(self, exp: Export, imp: Import, rank: int):
        # The torn-access detector: the owner must still hold every source page, the reader every
        # destination page, at the moment the write lands.
        if not exp.kv.holds(exp.handle):
            self.torn.append(f"torn read pull={exp.pid} rank={rank}")
        dest = imp.kv.dest_pages.get(imp.pid)
        if dest is None:
            self.torn.append(f"torn write pull={imp.pid} rank={rank}")
        else:
            src_keys = exp.handle.keys
            for b, groups in dest.items():
                for g in GROUPS:
                    groups[g] = exp.kv.committed[src_keys[b]][g]
                self.blocks_moved += 1
        if exp.cancelled or imp.cancelled:
            exp.failed = imp.failed = True
            return
        exp.done = True
        imp.done = True
        imp.verified = (imp.pid, rank) not in self.unverified_ranks

    def quiet(self, pid, rank) -> bool:
        return (pid, rank) not in self.in_flight


class Collective:
    def __init__(self, n):
        self.n = n
        self.barrier = threading.Barrier(n)
        self.slots = [None] * n

    def allgather(self, rank, obj):
        self.slots[rank] = obj
        self.barrier.wait()
        out = list(self.slots)
        self.barrier.wait()
        return out


@dataclass
class Faults:
    drop_pull_to: set = field(default_factory=set)  # owner ranks that never get a pull
    drop_data: bool = False
    drop_cancel: bool = False
    publish_fail_ranks: set = field(default_factory=set)  # owner ranks whose send never opens


# Report lag of the emulated lagged PP agreement (TLLM_PP_DISAGG_LAGGED_CONSENSUS=1) for Worlds built
# without an explicit ``lag``; 0 = the stock per-tick allgather.
DEFAULT_LAG = 0
# First-stage fast path (PrefixPullConfig.fast; only with a lag) for Worlds built without ``fast``.
DEFAULT_FAST = False


class World:
    def __init__(
        self,
        seed=0,
        world_size=2,
        timeout_s=2.0,
        pin_ttl_s=2.0,
        max_write_steps=3,
        lag=None,
        fast=None,
    ):
        self.lag = DEFAULT_LAG if lag is None else lag
        self.fast = DEFAULT_FAST if fast is None else fast
        self._lag_state = {}
        self.rng = random.Random(seed)
        self.clock = 0.0
        self.fabric = Fabric(self.rng, max_write_steps=max_write_steps)
        self.faults = Faults()
        self.instances: Dict[str, List["FakeBackend"]] = {}
        self.services: Dict[str, List[px.PrefixPullService]] = {}
        self.queues: Dict[str, List[px.HoldUntilImportedQueue]] = {}
        cfg = px.PrefixPullConfig(
            enabled=True, timeout_s=timeout_s, pin_ttl_s=pin_ttl_s, fast=self.fast
        )
        for inst in ("owner", "reader"):
            coll = Collective(world_size)
            backends = [FakeBackend(self, inst, r, world_size, coll) for r in range(world_size)]
            self.instances[inst] = backends
            self.services[inst] = [px.PrefixPullService(b, cfg) for b in backends]
            self.queues[inst] = [
                px.HoldUntilImportedQueue(FCFS(), service_lookup=(lambda s=s: s))
                for s in self.services[inst]
            ]
            if self.lag:
                for s in self.services[inst]:
                    s.set_lagged(True)

    def kv(self, inst, rank) -> FakeKV:
        return self.instances[inst][rank].kv

    def _tick_lagged(self, inst):
        """One iteration of pp_lagged_consensus.PPDisaggLaggedConsensus.step, in process: each
        follower's report reaches the first stage ``lag`` iterations after it was built."""
        svcs = self.services[inst]
        n = len(svcs)
        st = self._lag_state.setdefault(
            inst, {"it": 0, "q": {r: [] for r in range(1, n)}, "latest": {}}
        )
        reports = [s.lagged_report() for s in svcs]
        for r in range(1, n):
            st["q"][r].append(reports[r])
        if st["it"] - self.lag >= 0:
            for r in range(1, n):
                st["latest"][r] = st["q"][r].pop(0)
        decision = svcs[0].lagged_decide(reports[0], [st["latest"].get(r) for r in range(1, n)])
        for s in svcs:
            s.lagged_apply(decision)
        st["it"] += 1

    def tick(self, inst):
        if self.lag:
            self._tick_lagged(inst)
            return
        errors = []

        def run(service):
            try:
                service.tick()
            except BaseException as e:  # surfaced below
                errors.append(e)
                for b in self.instances[inst]:
                    b.coll.barrier.abort()

        threads = [threading.Thread(target=run, args=(s,)) for s in self.services[inst]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]

    def step(self, dt=0.01):
        self.tick("owner")
        self.tick("reader")
        self.fabric.progress()
        self.clock += dt

    def submit(self, rid, tokens, num_tokens, salt="s", mode=px.MOVE):
        hint = {"owner_ctx_endpoint": "owner", "num_tokens": num_tokens, "mode": mode}
        for q in self.queues["reader"]:
            item = SimpleNamespace(
                id=rid,
                request=SimpleNamespace(
                    py_scheduling_params=SimpleNamespace(prefix_source=hint),
                    input_token_ids=list(tokens),
                    cache_salt=salt,
                    multimodal_input=None,
                ),
            )
            q.add_requests([item])

    def drain(self, max_steps=2000, dt=0.01):
        for _ in range(max_steps):
            self.step(dt)
            idle = all(
                not s.imports and all(x.state == px.LeaseState.RELEASED for x in s.leases.values())
                for inst in self.services.values()
                for s in inst
            )
            if idle and not self.fabric.in_flight:
                return
        raise AssertionError("simulation did not settle")

    def popped(self, inst="reader") -> List[List[tuple]]:
        out = []
        for q in self.queues[inst]:
            items = []
            while q:
                item = q.pop_request()
                items.append((item.id, getattr(item.request, "py_prefix_pull_outcome", None)))
            out.append(items)
        return out


class FCFS:
    """Minimal stand-in for FCFSWaitingQueue (same contract, no tensorrt_llm import)."""

    def __init__(self):
        self.items = []

    def add_requests(self, reqs):
        self.items.extend(reqs)

    def prepend_requests(self, reqs):
        self.items[:0] = list(reqs)

    def prepend_request(self, req):
        self.items.insert(0, req)

    def pop_request(self):
        return self.items.pop(0)

    def peek_request(self):
        return self.items[0]

    def remove_by_ids(self, ids):
        self.items = [i for i in self.items if i.id not in ids]

    def __bool__(self):
        return bool(self.items)

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(list(self.items))


class FakeBackend:
    def __init__(self, world: World, inst: str, rank: int, world_size: int, coll: Collective):
        self.world = world
        self.inst = inst
        self.rank = rank
        self.world_size = world_size
        self.coll = coll
        self.tokens_per_block = TPB
        self.instance_name = inst
        self.reply_endpoint = f"{inst}/{rank}"
        self.reply_endpoints = [f"{inst}/{r}" for r in range(world_size)]
        self.dp_rank = 0
        self.kv = FakeKV(tag=inst)
        self.exports: Dict[int, Export] = {}
        self.imports: Dict[int, Import] = {}

    def allgather(self, obj):
        return self.coll.allgather(self.rank, obj)

    def now(self):
        return self.world.clock

    def send_pull(self, source, msg):
        payload = msg.to_bytes()
        for r, service in enumerate(self.world.services[source.owner_ctx_endpoint]):
            if msg.fast and r != 0:
                continue  # fast path: the owner's first rank forwards it in its decision
            if r not in self.world.faults.drop_pull_to:
                service.on_pull_message(payload)
        return True

    def send_data(self, endpoints, msg):
        if self.world.faults.drop_data:
            return
        for ep in endpoints:
            inst, r = ep.split("/")
            self.world.services[inst][int(r)].on_data_message(msg.to_bytes())

    def notify_owner_abort(self, imp):
        if self.world.faults.drop_cancel:
            return
        for r in range(self.world_size):
            exp = self.world.fabric.exports.get((imp.pull_id, r))
            if exp is None:
                self.world.fabric.pre_cancel.add((imp.pull_id, r))
            else:
                exp.cancelled = True

    # owner
    def owner_claim(self, lease):
        return self.kv.claim(lease.pull_id, lease.msg.tokens, lease.msg.cache_salt)

    def owner_publish(self, lease, num_tokens):
        if self.rank in self.world.faults.publish_fail_ranks:
            return None
        exp = Export(lease.pull_id, self.kv, lease.handle, num_tokens)
        if (lease.pull_id, self.rank) in self.world.fabric.pre_cancel:
            exp.cancelled = True
        self.world.fabric.exports[(lease.pull_id, self.rank)] = exp
        self.exports[lease.pull_id] = exp
        return exp

    def owner_poll(self, lease):
        exp = self.exports[lease.pull_id]
        quiet = self.world.fabric.quiet(lease.pull_id, self.rank)
        if exp.done:
            return px.SessionPoll.DONE, True, quiet
        if exp.failed or (exp.cancelled and quiet):
            return px.SessionPoll.FAILED, exp.dest_known, quiet
        return px.SessionPoll.PENDING, exp.dest_known, quiet

    def owner_cancel(self, lease):
        self.exports[lease.pull_id].cancelled = True

    def owner_release(self, lease, demote):
        assert self.world.fabric.quiet(lease.pull_id, self.rank), "owner released mid-write"
        self.world.fabric.exports.pop((lease.pull_id, self.rank), None)
        self.exports.pop(lease.pull_id, None)
        return self.kv.release(lease.handle, demote)

    def owner_holds(self, lease):
        return self.kv.holds(lease.handle)

    # reader
    def reader_probe(self, tokens, cache_salt):
        return self.kv.probe(list(tokens), cache_salt)

    def reader_allocate(self, imp, num_tokens):
        return self.kv.allocate(imp.pull_id, list(imp.tokens), imp.cache_salt, num_tokens)

    def reader_try_start(self, imp):
        rec = Import(imp.pull_id, self.kv, imp.handle)
        self.imports[imp.pull_id] = rec
        self.world.fabric.imports[(imp.pull_id, self.rank)] = rec
        return True

    def reader_poll(self, imp):
        rec = self.imports[imp.pull_id]
        quiet = self.world.fabric.quiet(imp.pull_id, self.rank)
        if rec.done:
            return px.SessionPoll.DONE, rec.verified, quiet
        if rec.failed:
            return px.SessionPoll.FAILED, False, quiet
        return px.SessionPoll.PENDING, False, quiet

    def reader_cancel(self, imp):
        self.imports[imp.pull_id].cancelled = True

    def reader_commit(self, imp):
        return self.kv.commit(imp.handle)

    def reader_free(self, imp):
        assert self.world.fabric.quiet(imp.pull_id, self.rank), "reader freed mid-write"
        self.world.fabric.imports.pop((imp.pull_id, self.rank), None)
        self.imports.pop(imp.pull_id, None)
        self.kv.free(imp.handle)


def _tokens(n, seed=1):
    return list(np.random.default_rng(seed).integers(0, 32000, size=n))


def _seed_owner(world, tokens, depth, salt="s", ranks=None):
    for r in ranks if ranks is not None else range(2):
        world.kv("owner", r).seed(tokens, salt, depth)


def _assert_rank_logs_equal(world):
    for inst in ("owner", "reader"):
        logs = [world.kv(inst, r).log for r in range(2)]
        assert logs[0] == logs[1], f"I4: {inst} ranks diverged: {logs}"


def _assert_nothing_held(world):
    for r in range(2):
        assert all(v == 0 for v in world.kv("owner", r).refs.values()), "leaked owner pin"
        assert not world.kv("reader", r).dest_pages, "leaked reader pages"
    assert not world.fabric.torn, world.fabric.torn


# ---------------------------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [px.MOVE, px.COPY])
def test_pull_commits_identical_pages_and_releases(mode):
    world = World()
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.submit(7, toks, num_tokens=64, mode=mode)
    assert [q.num_parked() for q in world.queues["reader"]] == [1, 1]
    assert [len(q) for q in world.queues["reader"]] == [1, 1]  # len counts parked
    assert not any(bool(q) for q in world.queues["reader"])  # not schedulable while parked
    world.drain()
    assert world.popped() == [[(7, "committed")], [(7, "committed")]]
    for r in range(2):
        reader, owner = world.kv("reader", r), world.kv("owner", r)
        assert reader.probe(toks, "s") == 64
        for k in range(1, 64 // TPB + 1):
            key = _key(toks[: k * TPB], "s")
            # Per-pool-group page identity, owner vs reader (full, SWA window, draft KV).
            assert reader.committed[key] == owner.committed[key]
        moved = owner.demoted
        assert len(moved) == (16 if mode == px.MOVE else 0)
        svc = world.services["owner"][r]
        if mode == px.MOVE:
            assert svc.counters.get("owner_moved_blocks_demoted") == 16
            assert svc.counters.get("owner_moved_blocks_planned") == 16
    assert world.fabric.blocks_moved == 2 * 16
    _assert_nothing_held(world)
    _assert_rank_logs_equal(world)
    snap = world.services["reader"][0].counters.snapshot()
    assert snap["imports_committed"] == 1 and snap["import_tokens"] == 64
    assert snap["import_p90_ms"] is not None


def test_owner_queue_length_keeps_the_owner_polling_while_a_lease_lives():
    world = World(max_write_steps=8)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.submit(1, toks, num_tokens=64)
    seen_live = False
    for _ in range(200):
        world.step()
        live = [len(q) for q in world.queues["owner"]]
        if any(s.leases for s in world.services["owner"]) and live[0] > 0:
            seen_live = True
        if not world.queues["reader"][0].num_parked():
            break
    assert seen_live
    world.drain()
    assert [len(q) for q in world.queues["owner"]] == [0, 0]
    assert not any(bool(q) for q in world.queues["owner"])


def test_reader_local_prefix_moves_only_missing_blocks():
    world = World()
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    for r in range(2):
        world.kv("reader", r).seed(toks, "s", 16)
    world.submit(1, toks, num_tokens=64)
    world.drain()
    assert world.fabric.blocks_moved == 2 * (16 - 4)
    assert all(world.kv("reader", r).probe(toks, "s") == 64 for r in range(2))
    _assert_nothing_held(world)
    _assert_rank_logs_equal(world)


def test_partial_owner_prefix_commits_longest_complete_chain():
    world = World()
    toks = _tokens(120)
    _seed_owner(world, toks, 40)  # the hint promises 100, the owner still holds 40
    world.submit(2, toks, num_tokens=100)
    world.drain()
    assert world.popped()[0] == [(2, "committed")]
    for r in range(2):
        assert world.kv("reader", r).probe(toks, "s") == 40
    _assert_nothing_held(world)


def test_no_park_when_local_hit_or_short_or_no_hint():
    # A local hit is no longer a rank-local skip at registration (PP stages' caches
    # diverge); the request parks for one agreement round, the first rank sends no pull, and every
    # rank releases it as skipped:local_hit at the same decision.
    world = World()
    toks = _tokens(80)
    for r in range(2):
        world.kv("reader", r).seed(toks, "s", 64)
    world.submit(3, toks, num_tokens=64)  # already local
    world.submit(4, _tokens(6), num_tokens=6)  # shorter than two blocks
    for q in world.queues["reader"]:
        q.add_requests([SimpleNamespace(id=5, request=SimpleNamespace(py_scheduling_params=None))])
        assert q.num_parked() == 1 and len(q) == 3
    world.drain()
    assert world.popped() == [[(3, "skipped:local_hit"), (4, None), (5, None)]] * 2
    for r in range(2):
        assert world.services["reader"][r].counters.get("skip_local_hit") == 1
        assert world.services["reader"][r].counters.get("pulls_sent") == 0
        assert world.services["owner"][r].counters.get("owner_pulls_received") == 0
    _assert_nothing_held(world)


# ---------------------------------------------------------------------------------------------
# Refusals, faults and bounds (I2, I3, I5)
# ---------------------------------------------------------------------------------------------


def test_owner_depth_mismatch_is_refused():
    world = World()
    toks = _tokens(80)
    world.kv("owner", 0).seed(toks, "s", 64)
    world.kv("owner", 1).seed(toks, "s", 48)  # ranks disagree: never export a torn layout
    world.submit(1, toks, num_tokens=64)
    world.drain()
    assert world.popped()[0] == [(1, "aborted:refused")]
    assert world.fabric.blocks_moved == 0
    assert all(world.services["owner"][r].counters.get("owner_refused") == 1 for r in range(2))
    _assert_nothing_held(world)
    _assert_rank_logs_equal(world)


def test_unverified_write_is_never_committed():
    world = World()
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    pid = px.make_pull_id("reader", 0)
    world.fabric.unverified_ranks.add((pid, 1))  # one rank cannot attest its bytes
    world.submit(1, toks, num_tokens=64)
    world.drain()
    assert world.popped()[0] == [(1, "aborted:unverified")]
    for r in range(2):
        assert ("commit", pid) not in world.kv("reader", r).log  # I3: no rank commits
        assert world.kv("reader", r).probe(toks, "s") == 0
    _assert_nothing_held(world)
    _assert_rank_logs_equal(world)


def test_owner_silent_reader_times_out():
    world = World(timeout_s=0.5)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.faults.drop_pull_to = {0, 1}
    world.submit(1, toks, num_tokens=64)
    for _ in range(40):
        world.step()
    assert world.popped()[0] == []  # still parked before the timeout
    for _ in range(20):
        world.step()
    assert world.popped()[0] == [(1, "aborted:timeout")]
    _assert_nothing_held(world)


def test_pull_reaching_one_owner_rank_expires_without_claim():
    world = World(pin_ttl_s=0.3, timeout_s=0.5)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.faults.drop_pull_to = {1}
    world.submit(1, toks, num_tokens=64)
    world.drain()
    assert world.services["owner"][0].counters.get("owner_pull_expired") == 1
    assert not any(op == "claim" for op, _ in world.kv("owner", 0).log)
    _assert_nothing_held(world)


def test_owner_pin_ttl_releases_when_reader_never_takes_the_offer():
    world = World(pin_ttl_s=0.2, timeout_s=0.6)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    for r in range(2):
        world.kv("reader", r).full = True  # the reader cannot allocate the destination ...
    world.faults.drop_cancel = True  # ... and its cancel never reaches the owner
    world.submit(1, toks, num_tokens=64)
    world.drain()
    assert world.popped()[0] == [(1, "aborted:alloc_failed")]
    assert all(
        world.services["owner"][r].counters.get("owner_pin_ttl_expired") == 1 for r in range(2)
    )
    _assert_nothing_held(world)
    _assert_rank_logs_equal(world)


def test_cancel_while_write_in_flight_frees_only_when_quiet():
    world = World(max_write_steps=12)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.submit(1, toks, num_tokens=64)
    for _ in range(200):
        world.step()
        if world.fabric.in_flight:
            break
    assert world.fabric.in_flight, "write never started"
    for q in world.queues["reader"]:
        q.remove_by_ids({1})
        assert q.num_parked() == 0
    world.drain()
    # The fabric would have recorded a torn write had the pages been freed before it landed.
    _assert_nothing_held(world)
    _assert_rank_logs_equal(world)
    assert world.popped()[0] == []
    svc = world.services["reader"][0]
    assert svc.counters.get("imports_aborted_cancelled") == 1


def test_owner_publish_failure_on_one_rank_aborts_and_frees_on_every_rank():
    # One owner rank cannot open its send: every rank must still leave CLAIMED together and free
    # at one decision (a rank that released alone would never report quiet and strand the rest).
    world = World(pin_ttl_s=0.2, timeout_s=0.6)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.faults.publish_fail_ranks = {1}
    world.submit(1, toks, num_tokens=64)
    world.drain()
    assert world.popped()[0] == [(1, "aborted:refused")]
    assert world.fabric.blocks_moved == 0
    assert world.services["owner"][1].counters.get("owner_publish_failed") == 1
    for r in range(2):
        svc = world.services["owner"][r]
        assert all(x.state == px.LeaseState.RELEASED for x in svc.leases.values())
        assert svc.num_background_work() == 0
        assert len(world.queues["owner"][r]) == 0
    _assert_nothing_held(world)
    _assert_rank_logs_equal(world)


def test_queue_length_is_identical_on_every_rank_between_ticks():
    # Every rank decides on its own whether to stop from len(waiting_queue): a pull that reached
    # one owner rank only, or sits unread in an inbox, must not make the ranks disagree.
    world = World(pin_ttl_s=0.3, timeout_s=0.5)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.faults.drop_pull_to = {1}
    world.submit(1, toks, num_tokens=64)
    world.tick("reader")  # rank 0 of the reader sends the pull: it lands in owner rank 0 only
    owner_queues = world.queues["owner"]
    assert [len(q) for q in owner_queues] == [0, 0]  # an unread inbox counts nowhere
    seen_pending = False
    for _ in range(100):
        world.step()
        lens = [len(q) for q in owner_queues]
        assert lens[0] == lens[1], f"rank-asymmetric len(): {lens}"
        seen_pending = seen_pending or lens[0] > 0
    assert seen_pending  # the arrived pull still kept every owner rank polling
    world.drain()
    assert [len(q) for q in owner_queues] == [0, 0]
    _assert_nothing_held(world)


def test_unvouched_import_blocks_cover_only_the_imported_part_below_the_window():
    from tensorrt_llm._torch.pyexecutor.kv_cache.draft_context_window import unvouched_import_blocks

    # local 8, imported 32 of a 40-token prompt, window 8 rows, 4-token blocks
    assert unvouched_import_blocks(8, 32, 40, 8, 4) == (2, 8)
    # the block holding a partial local match is received, so it is marked
    assert unvouched_import_blocks(10, 32, 40, 8, 4) == (2, 8)
    # the window reaches below the import end: only blocks below the window are marked
    assert unvouched_import_blocks(0, 32, 36, 16, 4) == (0, 5)
    # the whole import lies in the window: nothing to mark
    assert unvouched_import_blocks(0, 32, 34, 64, 4) == (0, 0)
    # a long new turn: every imported block lies below the window
    assert unvouched_import_blocks(4, 32, 200, 8, 4) == (1, 8)


def test_imported_blocks_cap_a_later_claim_but_not_the_parked_request():
    from tensorrt_llm._torch.pyexecutor.kv_cache.draft_context_window import (
        DraftContextWindowGuard,
        unvouched_import_blocks,
    )

    tpb, read, seed = 4, 8, 7
    guard = DraftContextWindowGuard(tokens_per_block=tpb, read_tokens=read, keep_tokens=16)
    prompt = _tokens(40)
    imported = prompt[:32]
    branch = prompt[:20] + _tokens(4, seed=2)  # a request sharing 20 imported tokens
    # Without marks the guard trusts every imported draft row: a claim of the shared 20 tokens
    # would inherit the branch's window rows [16, 20), which the owner never wrote.
    assert guard.claim_limit(branch, len(branch), seed, count=False) is None
    first, end = unvouched_import_blocks(0, len(imported), len(prompt), read, tpb)
    assert guard.mark_blocks(imported, first, end, seed) == end - first
    assert guard.claim_limit(branch, len(branch), seed, count=False) == 16
    # The parked request's own window [32, 40) lies on vouched or freshly computed rows.
    assert guard.claim_limit(prompt, len(prompt), seed, count=False) is None


def test_release_order_is_front_of_queue_and_identical_on_ranks():
    world = World()
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.submit(1, toks, num_tokens=64)
    for q in world.queues["reader"]:
        q.add_requests([SimpleNamespace(id=9, request=SimpleNamespace(py_scheduling_params=None))])
    world.drain()
    assert world.popped() == [[(1, "committed"), (9, None)], [(1, "committed"), (9, None)]]


# ---------------------------------------------------------------------------------------------
# 1,000 randomized cycles: no torn access, no leaked pin, ranks identical, move frees all
# ---------------------------------------------------------------------------------------------


def test_randomized_cycles_hold_all_invariants():
    world = World(seed=1234, timeout_s=0.8, pin_ttl_s=0.4, max_write_steps=6)
    rng = random.Random(99)
    committed = moved_planned = moved_demoted = 0
    rid = 0
    for batch in range(250):
        world.faults = Faults()
        for r in range(2):
            world.kv("reader", r).full = False
        fault = rng.choice(
            ["none"] * 6 + ["drop_pull", "drop_data", "full", "verify", "cancel", "mismatch"]
        )
        reqs = []
        for _ in range(4):
            rid += 1
            toks = _tokens(rng.randint(12, 60) * TPB, seed=rid)
            depth = rng.randint(3, len(toks) // TPB - 1) * TPB
            if fault == "mismatch" and len(reqs) == 0:
                world.kv("owner", 0).seed(toks, "s", depth)
                world.kv("owner", 1).seed(toks, "s", depth - TPB)
            else:
                _seed_owner(world, toks, depth)
            reqs.append((rid, toks, depth))
        if fault == "drop_pull":
            world.faults.drop_pull_to = {rng.randint(0, 1)}
        elif fault == "drop_data":
            world.faults.drop_data = True
        elif fault == "full":
            for r in range(2):
                world.kv("reader", r).full = True
        for rid_, toks, depth in reqs:
            mode = px.MOVE if rng.random() < 0.7 else px.COPY
            world.submit(rid_, toks, num_tokens=depth, mode=mode)
        if fault == "verify":
            pid = next(iter(world.services["reader"][0].imports))
            world.fabric.unverified_ranks.add((pid, rng.randint(0, 1)))
        if fault == "cancel":
            for _ in range(rng.randint(0, 6)):
                world.step()
            for q in world.queues["reader"]:
                q.remove_by_ids({reqs[0][0]})
        world.drain(max_steps=4000)
        popped = world.popped()
        assert popped[0] == popped[1]
        committed += sum(1 for _, outcome in popped[0] if outcome == "committed")
        assert not world.fabric.torn, world.fabric.torn
    for r in range(2):
        svc = world.services["owner"][r]
        moved_planned += svc.counters.get("owner_moved_blocks_planned")
        moved_demoted += svc.counters.get("owner_moved_blocks_demoted")
    _assert_nothing_held(world)
    _assert_rank_logs_equal(world)
    assert committed >= 500
    assert moved_planned > 0 and moved_demoted / moved_planned >= 0.99


# ---------------------------------------------------------------------------------------------
# Pure pieces: decisions, messages, hints, ids, knob off
# ---------------------------------------------------------------------------------------------


def test_decide_needs_every_rank_to_proceed_and_any_rank_to_abort():
    a = px.RankReport(own_arrived=[1, 2], own_claimed={3: 8, 4: 8}, imp_offer={5: 16}, imp_done=[6])
    b = px.RankReport(own_arrived=[1], own_claimed={3: 8, 4: 4}, imp_offer={5: 12}, imp_done=[6])
    b.imp_failed = {6: "unverified"}
    d = px.decide([a, b], tokens_per_block=4)
    assert d.claim == [1]
    assert d.offer == {3: 8, 4: 0}  # unequal claimed depth: refuse
    assert d.import_offer == {5: 12}
    assert d.import_commit == [] and d.import_abort == {6: "unverified"}


def test_wire_round_trips():
    msg = px.PrefixPullMsg(7, "inst", ["a", "b"], np.arange(10, dtype=np.int32), "salt", px.COPY)
    back = px.PrefixPullMsg.from_bytes(msg.to_bytes())
    assert back.pull_id == 7 and back.reply_endpoints == ["a", "b"] and back.mode == px.COPY
    np.testing.assert_array_equal(back.tokens, np.arange(10))
    data = px.PrefixDataMsg(7, 1, 4, px.PullStatus.OK, 128, 0)
    assert px.PrefixDataMsg.from_bytes(data.to_bytes()) == data
    rep = px.RankReport(own_claimed={1: 4}, imp_done=[3], imp_failed={5: "timeout"})
    assert px.RankReport.from_wire(rep.to_wire()) == rep


def test_hint_parsing():
    ok = px.PrefixSource.from_hint({"owner_ctx_endpoint": ["tcp://x"], "num_tokens": 64})
    assert ok == px.PrefixSource("tcp://x", 64, None, px.MOVE)
    assert px.PrefixSource.from_hint(None) is None
    assert px.PrefixSource.from_hint({"owner_ctx_endpoint": "", "num_tokens": 64}) is None
    assert px.PrefixSource.from_hint({"owner_ctx_endpoint": "e", "num_tokens": 0}) is None
    assert (
        px.PrefixSource.from_hint({"owner_ctx_endpoint": "e", "num_tokens": 9, "mode": "x"}) is None
    )
    attr = SimpleNamespace(owner_ctx_endpoint="e", num_tokens=9, owner_dp_rank=1, mode=px.COPY)
    assert px.PrefixSource.from_hint(attr).owner_dp_rank == 1


def test_pull_ids_are_deterministic_and_disjoint_from_local_ids():
    a = px.make_pull_id("inst", 5)
    assert a == px.make_pull_id("inst", 5) and a != px.make_pull_id("inst", 6)
    assert px.is_pull_id(a) and a < (1 << 63)
    assert not px.is_pull_id((1 << 40) - 1)


def test_knob_off_defaults(monkeypatch):
    monkeypatch.delenv(px.PREFIX_PULL_ENV, raising=False)
    assert not px.prefix_pull_enabled()
    assert px.PrefixPullConfig.from_env({}) == px.PrefixPullConfig()
    with pytest.raises(ValueError):
        px.PrefixPullConfig.from_env({px.PREFIX_PULL_ENV: "1", px.PREFIX_PULL_TIMEOUT_ENV: "0"})
    # Without a service the wrapper is a pass-through: nothing parked, nothing registered.
    q = px.HoldUntilImportedQueue(FCFS(), service_lookup=lambda: None)
    hint = {"owner_ctx_endpoint": "e", "num_tokens": 64}
    item = SimpleNamespace(
        id=1,
        request=SimpleNamespace(
            py_scheduling_params=SimpleNamespace(prefix_source=hint),
            input_token_ids=list(range(80)),
            cache_salt=None,
            multimodal_input=None,
        ),
    )
    q.add_requests([item])
    assert q.num_parked() == 0 and bool(q) and q.pop_request() is item


def test_create_waiting_queue_knob_off_is_plain(monkeypatch):
    waiting_queue = pytest.importorskip("tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue")
    from tensorrt_llm.llmapi.llm_args import WaitingQueuePolicy

    monkeypatch.delenv(px.PREFIX_PULL_ENV, raising=False)
    assert type(waiting_queue.create_waiting_queue(WaitingQueuePolicy.FCFS)) is (
        waiting_queue.FCFSWaitingQueue
    )
    assert type(waiting_queue.create_waiting_queue(WaitingQueuePolicy.PRIORITY)) is (
        waiting_queue.PriorityWaitingQueue
    )
    monkeypatch.setenv(px.PREFIX_PULL_ENV, "1")
    wrapped = waiting_queue.create_waiting_queue(WaitingQueuePolicy.FCFS)
    assert isinstance(wrapped, px.HoldUntilImportedQueue)
    assert type(wrapped.inner) is waiting_queue.FCFSWaitingQueue


# ---------------------------------------------------------------------------------------------
# Lagged PP agreement (TLLM_PP_DISAGG_LAGGED_CONSENSUS=1): the same scenarios with the follower
# reports reaching the first stage ``lag`` iterations late.
# ---------------------------------------------------------------------------------------------

_LAGGED_SCENARIOS = [
    "test_owner_queue_length_keeps_the_owner_polling_while_a_lease_lives",
    "test_reader_local_prefix_moves_only_missing_blocks",
    "test_partial_owner_prefix_commits_longest_complete_chain",
    "test_owner_depth_mismatch_is_refused",
    "test_unverified_write_is_never_committed",
    "test_owner_silent_reader_times_out",
    "test_pull_reaching_one_owner_rank_expires_without_claim",
    "test_owner_pin_ttl_releases_when_reader_never_takes_the_offer",
    "test_cancel_while_write_in_flight_frees_only_when_quiet",
    "test_owner_publish_failure_on_one_rank_aborts_and_frees_on_every_rank",
    "test_queue_length_is_identical_on_every_rank_between_ticks",
    "test_release_order_is_front_of_queue_and_identical_on_ranks",
    "test_randomized_cycles_hold_all_invariants",
]


@pytest.mark.parametrize("lag", [1, 2, 4])
@pytest.mark.parametrize("scenario", _LAGGED_SCENARIOS)
def test_lagged_agreement_scenarios(monkeypatch, lag, scenario):
    monkeypatch.setitem(globals(), "DEFAULT_LAG", lag)
    assert World().lag == lag
    globals()[scenario]()


@pytest.mark.parametrize("lag", [1, 3])
@pytest.mark.parametrize("mode", [px.MOVE, px.COPY])
def test_lagged_agreement_commits_identical_pages(monkeypatch, lag, mode):
    monkeypatch.setitem(globals(), "DEFAULT_LAG", lag)
    test_pull_commits_identical_pages_and_releases(mode)


def test_lagged_decide_waits_for_every_follower_and_never_redecides():
    world = World(lag=3)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.submit(1, toks, num_tokens=64)
    claims = []
    for _ in range(400):
        world.step()
        claims.append(sum(1 for op, _ in world.kv("owner", 0).log if op == "claim"))
    assert claims[-1] == 1  # claimed once, although stale follower reports kept "arrived" for 3 its
    assert claims[2] == 0  # nothing decided before the first follower report landed
    assert world.popped() == [[(1, "committed")], [(1, "committed")]]
    _assert_nothing_held(world)
    _assert_rank_logs_equal(world)


def test_lagged_expiry_tombstones_a_rank_that_never_saw_the_pull():
    world = World(lag=2, pin_ttl_s=0.3, timeout_s=0.5)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.faults.drop_pull_to = {1}
    world.submit(1, toks, num_tokens=64)
    world.drain()
    for r in range(2):
        svc = world.services["owner"][r]
        assert svc.counters.get("owner_pull_expired") == 1
        assert all(x.state == px.LeaseState.RELEASED for x in svc.leases.values())
        assert svc.num_background_work() == 0
    assert not any(op == "claim" for op, _ in world.kv("owner", 0).log)
    _assert_nothing_held(world)


def test_lagged_wire_round_trips():
    d = px.Decisions(
        claim=[3],
        offer={3: 64},
        owner_complete=[1],
        owner_abort=[2],
        owner_free=[4],
        import_offer={5: 32},
        import_commit=[6],
        import_abort={7: "timeout"},
        import_free=[8],
    )
    assert px.Decisions.from_wire(d.to_wire()) == d


@pytest.mark.parametrize("lag", [0, 2])
def test_first_pull_to_an_owner_is_an_unparked_copy_warmup(lag):
    """A cold owner/reader pair is warmed by an unparked copy-mode pull with its own timeout;
    later hints naming the same owner park as usual."""
    world = World(lag=lag)
    for svc in world.services["reader"] + world.services["owner"]:
        svc.config = dataclasses.replace(svc.config, warm=True, warm_timeout_s=30.0)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.submit(7, toks, num_tokens=64, mode=px.MOVE)
    # Not parked: the request is schedulable at once and is handed straight to the inner queue.
    assert [q.num_parked() for q in world.queues["reader"]] == [0, 0]
    assert all(bool(q) for q in world.queues["reader"])
    # A hint naming the same owner while its warm-up is in flight is not parked either.
    world.submit(9, _tokens(80, seed=9), num_tokens=64, mode=px.MOVE)
    assert [q.num_parked() for q in world.queues["reader"]] == [0, 0]
    world.drain()
    assert world.popped() == [[(7, None), (9, None)], [(7, None), (9, None)]]
    assert all(s.counters.get("skip_warming") == 1 for s in world.services["reader"])
    for r in range(2):
        snap = world.services["reader"][r].counters.snapshot()
        assert snap.get("warm_started") == 1 and snap.get("warm_committed") == 1
        assert "imports_committed" not in snap and snap["import_p90_ms"] is None
        assert world.kv("reader", r).probe(toks, "s") == 64
        assert not world.kv("owner", r).demoted  # copy mode: the owner chain is not demoted
    _assert_nothing_held(world)
    # The next hint naming the same owner parks and pulls as usual.
    toks2 = _tokens(80, seed=5)
    _seed_owner(world, toks2, 64)
    world.submit(8, toks2, num_tokens=64, mode=px.MOVE)
    assert [q.num_parked() for q in world.queues["reader"]] == [1, 1]
    world.drain()
    assert world.popped() == [[(8, "committed")], [(8, "committed")]]
    _assert_nothing_held(world)


def test_warmup_is_off_without_the_pull_and_on_by_default_with_it():
    assert not px.PrefixPullConfig.from_env({}).warm
    assert px.PrefixPullConfig.from_env({px.PREFIX_PULL_ENV: "1"}).warm
    assert not px.PrefixPullConfig.from_env(
        {px.PREFIX_PULL_ENV: "1", px.PREFIX_PULL_WARM_ENV: "0"}
    ).warm


def test_an_aborted_warmup_reopens_parking_at_once():
    world = World()
    for svc in world.services["reader"] + world.services["owner"]:
        svc.config = dataclasses.replace(svc.config, warm=True, warm_timeout_s=0.05)
    toks = _tokens(80)
    world.submit(7, toks, num_tokens=64, mode=px.MOVE)  # owner holds nothing: refused / times out
    world.drain()
    for s in world.services["reader"]:
        assert not s._warming and s.counters.get("warm_aborted") == 1
    toks2 = _tokens(80, seed=5)
    _seed_owner(world, toks2, 64)
    world.submit(8, toks2, num_tokens=64, mode=px.MOVE)
    assert [q.num_parked() for q in world.queues["reader"]] == [1, 1]
    world.drain()
    # The released request re-enters at the front of the queue.
    assert world.popped() == [[(8, "committed"), (7, None)], [(8, "committed"), (7, None)]]


# ---------------------------------------------------------------------------------------------
# First-stage fast path under the lagged agreement (PrefixPullConfig.fast)
# ---------------------------------------------------------------------------------------------

# Not here, with a fast-path twin below: the one-rank PULL (the fast PULL reaches only the first
# rank by design) and the depth mismatch (refused by the reader, not the owner).
_FAST_SCENARIOS = [
    x
    for x in _LAGGED_SCENARIOS
    if x
    not in (
        "test_pull_reaching_one_owner_rank_expires_without_claim",
        "test_owner_depth_mismatch_is_refused",
    )
]


@pytest.mark.parametrize("lag", [1, 2, 4])
@pytest.mark.parametrize("scenario", _FAST_SCENARIOS)
def test_fast_path_scenarios(monkeypatch, lag, scenario):
    monkeypatch.setitem(globals(), "DEFAULT_LAG", lag)
    monkeypatch.setitem(globals(), "DEFAULT_FAST", True)
    w = World()
    assert w.lag == lag and w.fast and all(s.fast for s in w.services["owner"])
    globals()[scenario]()


@pytest.mark.parametrize("lag", [1, 3])
@pytest.mark.parametrize("mode", [px.MOVE, px.COPY])
def test_fast_path_commits_identical_pages(monkeypatch, lag, mode):
    monkeypatch.setitem(globals(), "DEFAULT_LAG", lag)
    monkeypatch.setitem(globals(), "DEFAULT_FAST", True)
    test_pull_commits_identical_pages_and_releases(mode)


def _steps_to_commit(world, rid=1):
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.submit(rid, toks, num_tokens=64)
    for n in range(1, 400):
        world.step()
        if all(s.counters.get("imports_committed") == 1 for s in world.services["reader"]):
            return n
    raise AssertionError("no commit")


@pytest.mark.parametrize("lag", [2, 4, 7])
def test_fast_path_commit_does_not_wait_for_the_lag(lag):
    """The stock lagged path needs ~3 lagged rounds (owner claim, owner offer, reader offer,
    reader commit); the fast path decides claim, offer and commit on the first stage at once,
    so its latency does not grow with the lag (the follower reports only free and release)."""
    slow = _steps_to_commit(World(lag=lag, max_write_steps=1))
    fast_world = World(lag=lag, fast=True, max_write_steps=1)
    fast = _steps_to_commit(fast_world)
    assert fast <= 5, fast  # pull sent, claim+offer, allocate+start, write, commit
    assert slow >= fast + 2 * lag, (slow, fast)
    fast_world.drain()
    assert fast_world.popped() == [[(1, "committed")], [(1, "committed")]]
    for r in range(2):
        assert fast_world.services["owner"][r].counters.get("owner_fast_claims") == 1
        assert fast_world.services["owner"][r].counters.get("owner_claims") == 1
    _assert_nothing_held(fast_world)
    _assert_rank_logs_equal(fast_world)


def test_fast_path_pull_reaches_only_the_first_owner_rank_and_a_lost_pull_times_out():
    world = World(lag=2, fast=True, timeout_s=0.5, pin_ttl_s=0.3)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.faults.drop_pull_to = {0}
    world.submit(1, toks, num_tokens=64)
    world.drain()
    assert world.popped() == [[(1, "aborted:timeout")], [(1, "aborted:timeout")]]
    for r in range(2):
        assert not any(op == "claim" for op, _ in world.kv("owner", r).log)
        assert world.services["owner"][r].counters.get("owner_pulls_received") == 0
    _assert_nothing_held(world)


def test_fast_path_follower_done_message_is_required_for_commit():
    """The first reader rank never commits on its own verified receive alone."""
    world = World(lag=1, fast=True, timeout_s=0.5, max_write_steps=1)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    orig = world.instances["reader"][1].send_data

    def drop_done(endpoints, msg):
        if msg.status == px.PullStatus.RECV_DONE:
            return
        orig(endpoints, msg)

    world.instances["reader"][1].send_data = drop_done
    world.submit(1, toks, num_tokens=64)
    world.drain()
    # Without the side channel, the stock lagged intersection still commits (just later).
    assert world.popped() == [[(1, "committed")], [(1, "committed")]]
    _assert_nothing_held(world)
    _assert_rank_logs_equal(world)


def test_fast_wire_and_env():
    msg = px.PrefixPullMsg(
        pull_id=px.make_pull_id("r", 1),
        reader_instance="r",
        reply_endpoints=["a"],
        tokens=np.arange(8, dtype=np.int32),
        fast=True,
    )
    back = px.PrefixPullMsg.from_bytes(msg.to_bytes())
    assert back.fast and list(back.tokens) == list(range(8))
    assert px.PrefixPullConfig.from_env({px.PREFIX_PULL_ENV: "1"}).fast
    assert not px.PrefixPullConfig.from_env({}).fast


@pytest.mark.parametrize("lag", [1, 3])
def test_fast_path_owner_depth_mismatch_is_refused_by_the_reader(lag):
    """Each owner rank offers its own claimed depth; unequal offers are refused by the reader,
    whose cancel aborts the owner sends on every rank (nothing moves, nothing leaks)."""
    world = World(lag=lag, fast=True)
    toks = _tokens(80)
    world.kv("owner", 0).seed(toks, "s", 64)
    world.kv("owner", 1).seed(toks, "s", 48)
    world.submit(1, toks, num_tokens=64)
    world.drain()
    assert world.popped() == [[(1, "aborted:refused")], [(1, "aborted:refused")]]
    assert world.fabric.blocks_moved == 0
    for r in range(2):
        assert world.services["owner"][r].counters.get("owner_aborts") == 1
    _assert_nothing_held(world)


@pytest.mark.parametrize("lag", [1, 3])
def test_fast_path_owner_rank_with_nothing_refuses_and_every_rank_frees(lag):
    world = World(lag=lag, fast=True)
    toks = _tokens(80)
    world.kv("owner", 0).seed(toks, "s", 64)  # rank 1 holds nothing: claims nothing
    world.submit(1, toks, num_tokens=64)
    world.drain()
    assert world.popped() == [[(1, "aborted:refused")], [(1, "aborted:refused")]]
    assert world.fabric.blocks_moved == 0
    assert world.services["owner"][1].counters.get("owner_refused") == 1
    _assert_nothing_held(world)


def test_fast_path_warmup_and_preconnect_once_per_owner(monkeypatch):
    monkeypatch.setitem(globals(), "DEFAULT_FAST", True)
    calls = []
    monkeypatch.setattr(
        FakeBackend, "preconnect", lambda self, src: calls.append(self.rank) or 1, raising=False
    )
    test_first_pull_to_an_owner_is_an_unparked_copy_warmup(2)
    assert sorted(calls) == [0, 1]  # every reader rank, first sighting only
