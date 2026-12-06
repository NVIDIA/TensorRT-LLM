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
"""The engine adapter's park path without a GPU and without the engine.

The real `kv_pool_adapter.py`, a real master process, real links and the adapter's own threads; stand-ins for torch, the
page manager and the transfer agent.

One context rank runs the adapter. Two more ranks are plain links, driven by this script: they hold blocks, push
them into host memory when the master says so, and their memory is numpy arrays the stand-in mover copies between.
A block's content is a number made from its key, so every copy is checked.

What is checked, in this order:

  park      host memory falls below its mark: the adapter takes the park order at a poll, makes a keeper with new
            slots, a load thread copies the blocks (from its own host memory and from another rank's), the master
            hears `parked`, and the bytes in the keeper's slots are the right ones
  first     a request whose load is asked for while a park copy runs is copied before the park copy ends
  own GPU   a request of the same rank takes parked blocks out of the keeper by a copy inside the GPU, and blocks
            that stayed in host memory with them; when no block of the keeper is parked any more the master says
            drop, the adapter asks, and the keeper is closed at the let-go
  refuse    an order that no longer fits above the high mark is refused and no keeper is made
  failed    a copy that fails is reported, and its keeper is closed on the executor thread at the next poll; the
            master sends this rank no order for a while, then blocks are parked again (orders with several parts)
  old       an order that waited too long for the poll that takes it is refused, and no keeper is made
  queue     a keeper whose copy cannot be queued is closed at once and reported as failed, not left busy
  role      a generation rank lends nothing by default
  shutdown  no keeper and no thread is left

Run from the repository root, no GPU needed:  python -m kv_pool.tests.engine.adapter_park_sim
"""

import importlib.util
import os
import shutil
import sys
import tempfile
import threading
import time
import types

import numpy as np

from kv_pool.client.link import RankLink
from kv_pool.master import launch
from kv_pool.master.mirror import LET_GO, ON_GPU, ON_HOST, PARK, PUSH
from kv_pool.mover.nixl import DRAM, VRAM, Layout, host_layout

_REPO = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
MEM = {}  # address of a store -> its slots, one number per slot
EVENTS = []  # (what, thread name) in the order the copies ended
WARNINGS = []
_RANK = [0]
_ADDR = [1 << 40]


def new_store(nslots):
    _ADDR[0] += 1 << 32
    MEM[_ADDR[0]] = np.zeros(int(nslots), np.int64)
    return _ADDR[0]


def store(layout):
    return MEM[int(layout.regions[0][0])]


def val(key):
    return int.from_bytes(key[:4], "little") + 1


def keys_of(first, n):
    return [(first + i).to_bytes(4, "little") * 4 for i in range(n)]


# ------------------------------------------------------------------ stand-ins
class _Event:
    fail = 0  # how many of the next `record` calls raise

    def record(self, stream=None):
        if _Event.fail:
            _Event.fail -= 1
            raise RuntimeError("no event on this stream")

    def query(self):
        return True

    def synchronize(self):
        pass


class _Logger:
    def info(self, *a):
        pass

    def warning(self, msg, *a):
        WARNINGS.append(str(msg))

    error = warning


class Mover:
    """The transfer agent: copies between the numpy stores, a little slowly, and fails when told to."""

    delay = 0.0
    fail = 0

    def __init__(self, name="", rank=0, world=1, params=None, max_range=0):
        self.name, self.max_range = name, int(max_range)

    def register(self, layout):
        pass

    def desc(self):
        return b""

    def add_peer(self, name, desc):
        pass

    def move(self, op, local, lslots, remote, rslots):
        return _copy(local, lslots, remote, rslots, op == "read", "net")


class Copier:
    def copy(self, dst, dslots, src, sslots):
        return _copy(
            dst,
            dslots,
            src,
            sslots,
            True,
            "gpu" if src.kind == VRAM and dst.kind == VRAM else "local",
        )


def _copy(local, lslots, remote, rslots, read, how):
    if Mover.delay:
        time.sleep(Mover.delay)
    if Mover.fail:
        Mover.fail -= 1
        raise RuntimeError("the stand-in transfer failed")
    lslots, rslots = np.asarray(lslots, np.int64), np.asarray(rslots, np.int64)
    if read:
        store(local)[lslots] = store(remote)[rslots]
    else:
        store(remote)[rslots] = store(local)[lslots]
    EVENTS.append((how, threading.current_thread().name, int(lslots.size)))
    return 8 * int(lslots.size)


class _HostMemory:
    def __init__(self, nbytes, numa_node=None):
        self.nbytes, self.numa_node = int(nbytes), numa_node
        self.address = new_store(self.nbytes // 8)


class _Cache:
    """A keeper cache of the stand-in page manager: it holds slots until it is closed."""

    def __init__(self, pages, slots):
        self.pages, self.slots, self.closed_by = pages, slots, None

    def close(self):
        if self.closed_by is None:
            self.closed_by = threading.current_thread().name
            self.pages.free.update(self.slots)
            self.pages.closed.append(self)


class Pages:
    """The KV cache manager as far as the adapter's park path uses it."""

    tokens_per_block = 64

    def __init__(self, nslots):
        self.nslots = int(nslots)
        self.base = new_store(nslots)
        self.free = set(range(self.nslots))
        self.closed = []
        self.impl = types.SimpleNamespace(clear_stats_excluded=lambda kid: None)
        self._stream = object()

    def take(self, n):
        """N slots for a request, the highest free ones first, as the page manager hands them out."""
        got = sorted(self.free, reverse=True)[:n]
        assert len(got) == n, "the stand-in GPU is full"
        self.free.difference_update(got)
        return np.asarray(got, np.int64)

    def give(self, slots):
        self.free.update(int(s) for s in slots)

    def kv_pool_new_keeper(self, kid, n):
        assert threading.current_thread() is threading.main_thread(), (
            "a keeper was made off the executor thread"
        )
        if len(self.free) < n:
            return None
        slots = self.take(n).tolist()
        return _Cache(self, slots), slots

    def pool_group_statistics(self):
        return [types.SimpleNamespace(total=self.nslots, available=len(self.free))]


def load_adapter():
    """The real adapter module, with stand-ins for what it imports from torch and the engine."""
    cuda = types.SimpleNamespace(
        Event=_Event,
        Stream=lambda *a, **k: object(),
        current_stream=lambda: object(),
        current_device=lambda: 0,
        set_device=lambda d: None,
    )
    sys.modules["torch"] = types.SimpleNamespace(cuda=cuda)
    for name in (
        "tensorrt_llm",
        "tensorrt_llm._torch",
        "tensorrt_llm._torch.pyexecutor",
        "tensorrt_llm._torch.pyexecutor.connectors",
    ):
        pkg = types.ModuleType(name)
        pkg.__path__ = []
        sys.modules[name] = pkg
    utils = types.ModuleType("tensorrt_llm._utils")
    utils.mpi_rank, utils.mpi_world_size = (lambda: _RANK[0]), (lambda: 3)
    sys.modules["tensorrt_llm._utils"] = utils
    log = types.ModuleType("tensorrt_llm.logger")
    log.logger = _Logger()
    sys.modules["tensorrt_llm.logger"] = log
    lay = types.ModuleType("tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout")

    def build_kv_cache_layout_v2(manager):
        region = types.SimpleNamespace(
            base=manager.base,
            stride=8,
            size=8,
            num_slots=manager.nslots,
            buffers=[types.SimpleNamespace(role="key")],
        )
        group = types.SimpleNamespace(regions=[region], bytes_per_page=region.size)
        return types.SimpleNamespace(groups=[group], tokens_per_block=64)

    lay.build_kv_cache_layout_v2 = build_kv_cache_layout_v2
    sys.modules[lay.__name__] = lay
    name = "tensorrt_llm._torch.pyexecutor.kv_pool_adapter"
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_REPO, "tensorrt_llm", "_torch", "pyexecutor", "kv_pool_adapter.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    mod.NixlMover, mod.LocalCopier, mod.HostMemory = Mover, Copier, _HostMemory
    mod.gpu_numa_node = lambda device: None
    mod._PARK_CHUNK = 32  # several pieces per order, so that a request can come between them
    return mod


class Peer:
    """A rank that is only a link: it holds chains on its GPU and pushes them out when the master says so."""

    def __init__(self, addr, name, gpu_slots, host_slots):
        self.gpu = Layout(VRAM, 0, [(new_store(gpu_slots), 8, 8)], gpu_slots, name, name)
        self.host = (
            host_layout(new_store(host_slots), host_slots, self.gpu, name, name)
            if host_slots
            else None
        )
        self.link = RankLink(
            addr,
            name,
            node=name,
            host_slots=host_slots,
            info=dict(agent=name, desc=b"", gpu=self.gpu, host=self.host, numa=None),
        )
        self.next_slot = 0
        self.next_kid = 1
        self.layouts = {}

    def chain(self, keys):
        """Write a chain into this rank's GPU and report it."""
        slots = np.arange(self.next_slot, self.next_slot + len(keys))
        self.next_slot += len(keys)
        store(self.gpu)[slots] = [val(k) for k in keys]
        self.link.have(keys, slots)
        return slots

    def push_out(self, keys, slots, hosts):
        """Keep the chain, ask to let it go, and do the push the master orders. `hosts`: rank -> host layout."""
        kid = self.next_kid
        self.next_kid += 1
        self.link.kept(keys, slots, kid=kid)
        self.link.leaving(keys[-1], kid, 1, keys, slots)
        got = wait_orders(
            self.link,
            lambda o: any(x[0] == LET_GO for x in o),
            act=lambda o: self._push(o, slots, hosts),
        )
        assert any(x[0] == LET_GO and x[2] == kid for x in got), got

    def _push(self, order, slots, hosts):
        if order[0] != PUSH:
            return
        for r, pos, hs in order[5]:
            store(hosts[r])[np.asarray(hs, np.int64)] = store(self.gpu)[
                slots[np.asarray(pos, np.int64)]
            ]
        self.link.pushed(order[1], True)


def wait_orders(link, done, act=None, timeout=20.0):
    end = time.time() + timeout
    seen = []
    while time.time() < end:
        for o in link.orders():
            seen.append(o)
            if act is not None:
                act(o)
        if done(seen):
            return seen
        time.sleep(0.005)
    raise AssertionError(f"orders did not come: {seen}")


def poll_until(pool, cond, timeout=20.0, what=""):
    end = time.time() + timeout
    while time.time() < end:
        pool.poll()
        if cond():
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out: {what}; warnings: {WARNINGS[-5:]}")


def check_keeper(pool, kid):
    """Every slot of a parked keeper holds the block of its key."""
    k = pool.parked[kid]
    got = store(pool.gpu)[np.asarray(k.slots, np.int64)]
    assert (got == [val(key) for key in k.keys]).all(), "wrong bytes in a parked keeper"
    return len(k.keys)


def load(pool, pages, rid, keys, want_kinds=None):
    """A request takes the leading blocks of `keys` through the pool, as the connector does. Returns its slots."""
    grant = pool.acquire(keys)
    assert grant is not None and grant.n == len(keys), (grant and grant.n, len(keys))
    if want_kinds is not None:
        want_kinds(grant)
    dst = pages.take(grant.n)
    pool.start_load(rid, grant, dst)
    return dst


def finish_load(pool, rid, keys, dst):
    done = []
    poll_until(pool, lambda: done.extend(pool.load_finished([rid])) or done, what=f"load {rid}")
    assert not pool.take_failed_loads(), f"load {rid} failed: {WARNINGS[-3:]}"
    assert (store(pool.gpu)[dst] == [val(k) for k in keys]).all(), f"wrong bytes in request {rid}"
    pool.link.have(keys, dst)  # what the commit reports: this GPU is their home now


def main():
    tmp = tempfile.mkdtemp(prefix="kv_pool_adapter_")
    env = dict(
        TRTLLM_KV_POOL="1",
        TRTLLM_KV_POOL_MASTER_FILE=os.path.join(tmp, "kv_pool.addr"),
        TRTLLM_KV_POOL_MOVE="1",
        TRTLLM_KV_POOL_HOST_MEMORY=str(8 * 256),
        TRTLLM_KV_POOL_LOAD_WORKERS="1",
        TRTLLM_KV_POOL_ROLE="context",
        TRTLLM_KV_POOL_SPARE_WINDOW="0.3",
    )
    os.environ.update(env)
    links, pool = [], None
    try:
        mod = load_adapter()
        # as a server's yaml would give it: only the rank that starts the master can hand this to the master
        mod._CONFIG["TRTLLM_KV_POOL_HOST_FREE"] = "0.50,0.80"
        # role: a generation rank lends nothing unless the setting says all
        os.environ["TRTLLM_KV_POOL_ROLE"] = "generation"
        assert not mod.KvPoolAdapter(Pages(100), lookahead=1).lend
        os.environ["TRTLLM_KV_POOL_GPU_ROOM"] = "all"
        assert mod.KvPoolAdapter(Pages(100), lookahead=1).lend
        os.environ["TRTLLM_KV_POOL_GPU_ROOM"] = "none"
        os.environ["TRTLLM_KV_POOL_ROLE"] = "context"
        assert not mod.KvPoolAdapter(Pages(100), lookahead=1).lend
        del os.environ["TRTLLM_KV_POOL_GPU_ROOM"]
        for name, bad in (
            ("TRTLLM_KV_POOL_GPU_ROOM", "gen"),
            ("TRTLLM_KV_POOL_HOST_FREE", "0.3,0.1"),
        ):
            os.environ[name] = bad
            try:
                mod.KvPoolAdapter(Pages(100), lookahead=1)
                raise AssertionError(f"{name}={bad} was accepted")
            except ValueError as e:
                assert name in str(e), e
            del os.environ[name]
        print(
            "PASS role: generation lends only with 'all', context not with 'none'; wrong settings stop the server"
        )

        pages = Pages(2000)
        pool = mod.KvPoolAdapter(pages, lookahead=1)
        pool.serving = True
        assert pool.lend and pool.spare_window == 0.3
        poll_until(pool, lambda: pool.ready, what="connect")
        me = pool.link.rank
        with open(pool.master_file + ".log") as fh:
            assert "host memory keeps 50.00% to 80.00%" in fh.read(), (
                "the master did not get the rank's settings"
            )
        addr = launch.ensure_master(pool.master_file)
        other = Peer(addr, "peer-host", 100, 256)
        user = Peer(addr, "peer-gpu", 2000, 0)
        links += [other.link, user.link]
        hosts = {me: pool._peer(me, ON_HOST), other.link.rank: other.host}
        assert hosts[me].kind == DRAM
        # the rank lends once its room has stayed free for the spare window
        poll_until(pool, lambda: pool.link.stats()["spare"].get(me, 0) > 0, what="room report")
        st = pool.link.stats()
        assert st["spare"][me] == 2000 - 400, st["spare"]  # all free, minus the high mark of 20 %
        print(f"PASS room: the master knows {st['spare'][me]} spare slots of 2000")

        # ---- park: two chains of 200 blocks go to host memory (512 slots, marks 256 and 410 free)
        fast = keys_of(5000, 40)
        user.chain(fast)  # stays on the other rank's GPU: read during the park copy below
        a, b = keys_of(0, 200), keys_of(1000, 200)
        Mover.delay = 0.05
        user.push_out(a, user.chain(a), hosts)
        user.push_out(b, user.chain(b), hosts)
        poll_until(pool, lambda: pool._parks_open > 0, what="park order")
        assert pool.parked and all(k.busy for k in pool.parked.values())
        # ---- first: a request that comes now is copied before the park copies have ended

        def on_other_gpu(g):
            assert (g.src == user.link.rank).all() and (g.kind == ON_GPU).all()

        dst = load(pool, pages, 1, fast, on_other_gpu)
        finish_load(pool, 1, fast, dst)
        # the park orders: the 200 blocks of the older chain, and the end of the younger one up to the high mark
        poll_until(
            pool,
            lambda: pool.link.stats()["parked_now"] == 298
            and pool._parks_open == 0
            and not any(k.busy for k in pool.parked.values()),
            what="park copies",
        )
        Mover.delay = 0.0
        sizes = [e[2] for e in EVENTS]
        assert all(e[1].startswith("kv_pool_load") for e in EVENTS), (
            "a copy ran off the load threads"
        )
        assert 40 in sizes and max(n for n in sizes if n != 40) <= 32, sizes
        after = sizes[sizes.index(40) + 1 :]
        assert after, "the park copies ended before the request's load: nothing was checked"
        print(f"PASS first: a request's load was copied with {len(after)} park pieces still to go")
        n_order = sum(check_keeper(pool, k) for k in pool.parked)
        st = pool.link.stats()
        assert (
            n_order == 298
            and st["parked"] == 298
            and st["park_failed"] == 0
            and st["lent"][me] == 298
        ), st
        assert st["host_evicted"] == 0 and st["forgotten"] == 0, (
            "blocks were dropped although a GPU had room"
        )
        how = {e[0] for e in EVENTS if e[2] != 40}
        assert how == {"net", "local"}, f"the parks did not read both host memories: {how}"
        assert pool.summary()["lent"] == 298 and len(pages.free) == 2000 - 298 - 40
        print(
            f"PASS park: 298 blocks parked in {len(pool.parked)} keepers, host free {st['host_free']}, nothing "
            f"dropped"
        )

        # ---- own GPU: requests of this rank take every parked block; a keeper is dropped when none of its is left
        (kid_a,) = [k for k, v in pool.parked.items() if set(v.keys) <= set(a)]
        (kid_b,) = [k for k in pool.parked if k != kid_a]
        assert set(pool.parked[kid_a].keys) == set(a), "the older chain is not parked as a whole"
        assert pool.parked[kid_b].keys and set(pool.parked[kid_b].keys) == set(b[-98:]), (
            "not the end of the chain"
        )
        del EVENTS[:]

        def all_own_gpu(g):
            assert (g.src == me).all() and (g.kind == ON_GPU).all(), (
                "parked blocks of this GPU were not granted"
            )

        dst_a = load(pool, pages, 2, a, all_own_gpu)
        finish_load(pool, 2, a, dst_a)
        assert [e[0] for e in EVENTS] == ["gpu"], EVENTS
        poll_until(pool, lambda: kid_a not in pool.keepers, what="drop of the first emptied keeper")
        assert kid_b in pool.parked and pool.lent == 98, (
            "a keeper was dropped while its blocks are still parked"
        )

        def mixed(g):
            own = (g.src == me) & (g.kind == ON_GPU)
            assert own[-98:].all() and (g.kind[:-98] == ON_HOST).all(), g.kind

        dst_b = load(pool, pages, 3, b, mixed)
        finish_load(pool, 3, b, dst_b)
        poll_until(
            pool, lambda: kid_b not in pool.keepers, what="drop of the second emptied keeper"
        )
        assert all(c.closed_by == threading.main_thread().name for c in pages.closed)
        assert not pool.parked and pool.lent == 0
        st = pool.link.stats()
        assert st["parked_taken"] == 298 and st["parked_now"] == 0 and st["drop_orders"] == 2, st
        assert len(pages.free) == 2000 - 40 - 400
        print(
            f"PASS own GPU: {st['parked_taken']} parked blocks read inside the GPU, keeper dropped at the let-go"
        )

        # ---- refuse: the rank's own use grew after its last report, the order does not fit any more
        poll_until(
            pool, lambda: pool.link.stats()["spare"].get(me, 0) == 1160, what="room after the drops"
        )
        closed = len(pages.closed)
        held = pages.take(len(pages.free) - 380)  # 380 free: below the high mark of 400
        c = keys_of(2000, 200)
        user.push_out(c, user.chain(c), hosts)
        d = keys_of(3000, 200)
        user.push_out(d, user.chain(d), hosts)
        poll_until(pool, lambda: pool.counts["park_refused"] > 0, what="refused order")
        assert not pool.parked and len(pages.closed) == closed and pool._parks_open == 0
        poll_until(pool, lambda: pool.link.stats()["park_failed"] > 0, what="refusal at the master")
        print(
            f"PASS refuse: order refused, no keeper made (master: {pool.link.stats()['park_failed']} blocks not "
            f"parked)"
        )

        # ---- failed: room again, but the copy fails once; the keeper is closed at a poll
        poll_until(
            pool, lambda: pool.link.stats()["spare"].get(me, 0) == 0, what="report of no spare room"
        )
        pages.give(held)
        poll_until(pool, lambda: pool.link.stats()["spare"].get(me, 0) > 0, what="room again")
        Mover.fail = 1
        not_parked = pool.link.stats()["park_failed"]
        for first in (6000, 7000):
            more = keys_of(first, 200)
            user.push_out(more, user.chain(more), hosts)
        poll_until(pool, lambda: pool.counts["park_failed"] > 0, what="failed copy")
        failed = pages.closed[closed]
        assert failed.closed_by == threading.main_thread().name, (
            "a keeper was closed off the executor thread"
        )
        assert any("park" in w and "failed" in w for w in WARNINGS), WARNINGS
        # the master leaves this rank alone for a while (5 s), then orders again, and the blocks arrive
        poll_until(
            pool,
            lambda: pool.link.stats()["park_failed"] > not_parked,
            what="failure at the master",
        )
        orders = pool.link.stats()["park_orders"]
        end = time.time() + 4.0
        poll_until(pool, lambda: time.time() > end, what="the pause after a failed copy")
        assert pool.link.stats()["park_orders"] == orders and pool.counts["park_failed"] == 1, (
            "orders in the pause"
        )
        end = time.time() + 1.5
        poll_until(pool, lambda: time.time() > end, what="the end of the pause")
        for first in (8000, 9000):
            more = keys_of(first, 200)
            user.push_out(more, user.chain(more), hosts)
        poll_until(
            pool,
            lambda: pool.parked and pool._parks_open == 0 and pool.link.stats()["parked_now"] >= 64,
            what="park after the failed one",
        )
        assert not [w for w in WARNINGS if "park" in w][1:], WARNINGS
        for k, v in list(pool.parked.items()):
            if not v.busy:
                check_keeper(pool, k)
        st = pool.link.stats()
        print(
            f"PASS failed: keeper of the failed copy closed at a poll; {st['parked_now']} blocks parked afterwards"
        )

        # ---- old: an order that waited too long for the poll that takes it is refused, and no keeper is made
        refused, closed, lent = pool.counts["park_refused"], len(pages.closed), pool.lent
        old = keys_of(12000, 64)
        pool.link._park_at[990001] = time.monotonic() - 10.0
        pool._take_park((PARK, 990001, old, [(me, np.arange(64))]))
        assert (
            pool.counts["park_refused"] == refused + 1
            and pool.lent == lent
            and len(pages.closed) == closed
        )
        # ---- queue: the event for the copy cannot be made; the keeper is closed here and reported as failed
        _Event.fail = 1
        pool._take_park((PARK, 990002, old, [(me, np.arange(64))]))
        assert (
            not _Event.fail
            and pool.lent == lent
            and pool._parks_open == 0
            and pool.counts["park_failed"] == 2
        )
        assert (
            len(pages.closed) == closed + 1
            and pages.closed[-1].closed_by == threading.main_thread().name
        )
        assert any("could not be queued" in w for w in WARNINGS), WARNINGS
        poll_until(
            pool,
            lambda: pool.link.stats()["park_void"] >= 2,
            what="the master hears of both orders",
        )
        print(
            "PASS old, queue: an old order is refused; a keeper that cannot be queued is closed, not left busy"
        )

        # ---- the log line and shutdown
        pool._stats_at = 0.0
        infos = []
        mod.logger.info = infos.append
        pool.poll()
        line = [x for x in infos if x.startswith("KV pool stats")][-1]
        assert "| parks n=" in line and "park_refused" in line and "'lent'" in line, line
        pool.shutdown()
        assert not pool.keepers and not pool.parked and len(pages.free) == 2000 - 40 - 400
        for t in pool._threads:
            t.join(5.0)
            assert not t.is_alive(), f"thread {t.name} did not stop"
        print("PASS shutdown: every keeper closed, every thread ended")
        print(
            "park part of the statistics line:",
            line[line.index("| parks") : line.index("| executor")].strip(),
        )
        return 0
    except AssertionError as e:
        print("FAIL", repr(e))
        for w in WARNINGS[-10:]:
            print("  warning:", w)
        raise
    finally:
        for x in links:
            try:
                x.close()
            except Exception:  # noqa: BLE001, S110 - closing
                pass
        if pool is not None and pool.link is not None:
            pool.link.close()
        for c in launch._children:
            c.terminate()
        launch._children.clear()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
