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
"""The whole pool over sockets: a master server, one client per rank with its own mover threads, host agents.

Users run concurrently. Each turn goes through a ctx rank (acquire, compute, publish), is handed over to a gen rank
(reserve, copy, adopt), decodes (publish generated blocks) and ends. Arenas are mapped files, so every block a
request reads is checked byte for byte, and at the end the master's tables are checked against the bytes.

Run:  python -m kv_pool.tests.test_pool_threads [users] [turns]
"""

import random
import shutil
import sys
import tempfile
import threading
import time

from kv_pool.arena.host import HostAgent
from kv_pool.client.api import KvPool
from kv_pool.master.server import Server
from kv_pool.mover.shm import MappedArena, MappedMover
from kv_pool.tests.test_master import BLOCK, check_tables, content, key_of


def wait_for(cond, what, timeout=60.0):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out: " + what
        time.sleep(0.0005)


def run(users=8, turns=25, seed=0, ctx_slots=64, gen_slots=128, host_slots=220):
    tmp = tempfile.mkdtemp(prefix="kv_pool_test_")
    srv = Server(("127.0.0.1", 0))
    threading.Thread(target=srv.serve, daemon=True).start()
    mem, pools, agents = {}, {}, []
    try:
        for rank in range(8):
            nslots = ctx_slots if rank < 4 else gen_slots
            path = f"{tmp}/gpu{rank}"
            arena = MappedArena(path, nslots, BLOCK, create=True)
            mover = MappedMover(BLOCK)
            pool = KvPool(
                srv.address,
                rank,
                node=rank // 4,
                nslots=nslots,
                mover=mover,
                low=0.15,
                high=0.3,
                where=path,
            )
            mover.bind(pool)
            mover.arenas[pool.arena] = arena
            mem[pool.arena] = arena.view
            pools[rank] = pool
        for node in range(2):
            path = f"{tmp}/host{node}"
            arena = MappedArena(path, host_slots, BLOCK, create=True)
            ag = HostAgent(srv.address, node, host_slots, path)
            agents.append(ag)
            mem[ag.arena] = arena.view
        count = dict(turns=0, checked=0, retry=0)
        lock = threading.Lock()
        errors = []

        def check(pool, slots, keys):
            v = mem[pool.arena]
            for s, k in zip(slots, keys):
                assert (v[s] == content(k)).all(), "wrong bytes"

        def user(u):
            rng = random.Random(seed * 1000 + u)
            fork = rng.randint(2, 4)
            length = [rng.randint(4, 12)] * 3
            try:
                for _ in range(turns):
                    b = rng.choice([0, 0, 1, 2])
                    length[b] = min(length[b] + rng.randint(1, 4), 36)
                    n = length[b]
                    keys = [key_of(u, b, i, fork) for i in range(n)]
                    ctx = pools[rng.randrange(4)]
                    while True:
                        lease = ctx.acquire(keys)
                        lease.wait_granted(30)
                        fresh = ctx.reserve(lease, n - lease.n)
                        if fresh.size == n - lease.n:
                            break
                        ctx.release(lease)
                        with lock:
                            count["retry"] += 1
                        time.sleep(0.002)
                    wait_for(lease.ready, "blocks of an acquire")
                    hit = lease.n
                    slots = list(lease.slots) + list(fresh)
                    check(ctx, slots[:hit], keys[:hit])
                    for i in range(hit, n):
                        mem[ctx.arena][slots[i]] = content(keys[i])
                    ctx.publish(lease, keys[hit:], fresh, hit)
                    gen = pools[4 + rng.randrange(4)]
                    while True:
                        gl = gen.acquire([])
                        gl.wait_granted(30)
                        gs = gen.reserve(gl, n)
                        if gs.size == n:
                            break
                        gen.release(gl)
                        with lock:
                            count["retry"] += 1
                        time.sleep(0.002)
                    check(ctx, slots, keys)
                    mem[gen.arena][gs] = mem[ctx.arena][slots]
                    if rng.random() < 0.8:
                        gen.adopt(gl, lease.lid, keys, gs)
                    else:
                        gen.publish(gl, keys, gs, 0)
                    ctx.release(lease)
                    gslots = list(gs)
                    extra = rng.randint(0, 2)
                    if extra and n + extra <= 36:
                        es = gen.reserve(gl, extra)
                        if es.size == extra:
                            new = [key_of(u, b, n + i, fork) for i in range(extra)]
                            for i in range(extra):
                                mem[gen.arena][es[i]] = content(new[i])
                            gen.publish(gl, new, es, n)
                            keys, gslots = keys + new, gslots + list(es)
                            length[b] = n + extra
                        elif es.size:
                            pass  # stays a private slot of the lease
                    check(gen, gslots, keys)
                    gen.release(gl)
                    with lock:
                        count["turns"] += 1
                        count["checked"] += hit + n + len(keys)
            except Exception as e:  # noqa: BLE001 - reported by the main thread
                import traceback

                traceback.print_exc()
                errors.append(e)

        threads = [threading.Thread(target=user, args=(u,)) for u in range(users)]
        t0 = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        any_pool = pools[0]
        wait_for(
            lambda: any_pool.stats()["tasks"] == 0 and any_pool.stats()["leases"] == 0,
            "the pool to settle",
        )
        with srv.lock:
            blocks = check_tables(srv.d, mem, final=True)
        st = any_pool.stats()
        count.update(
            seconds=round(time.time() - t0, 2),
            blocks_at_rest=blocks,
            master_calls=st["calls"],
            master_busy_s=round(st["busy_s"], 3),
            moved=st["moved"],
            copied=st["copied"],
            pushed=st["pushed"],
            evicted=st["evicted"],
            revived=st["revived"],
        )
        return count
    finally:
        for p in pools.values():
            p.close()
        for a in agents:
            a.close()
        srv.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_pool_over_sockets():
    c = run(users=6, turns=12)
    assert c["turns"] == 72 and c["moved"] > 0


if __name__ == "__main__":
    users = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    turns = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    print(run(users, turns))
