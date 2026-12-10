# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Several ranks start at once: exactly one master comes up, all of them find it, and let-go orders flow.

Run:  python -m kv_pool.tests.test_launch
"""

import os
import shutil
import tempfile
import threading
import time

from kv_pool.client.link import RankLink
from kv_pool.master import launch
from kv_pool.master.mirror import DROP, LET_GO, ON_GPU, ON_HOST, PARK, PUSH


def test_launch():
    tmp = tempfile.mkdtemp(prefix="kv_pool_launch_")
    path = os.path.join(tmp, "kv_pool.addr")
    got, links = [], []
    try:

        def start(i):
            got.append(
                launch.ensure_master(path, timeout=60.0, log=os.path.join(tmp, "master.log"))
            )

        threads = [threading.Thread(target=start, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(got) == 8 and len(set(got)) == 1, got
        assert len(launch._children) == 1, "more than one master was started"
        a = RankLink(got[0], "ctx0")
        b = RankLink(got[0], "gen0")
        links += [a, b]
        keys = [bytes([i]) * 16 for i in range(5)]
        a.have(keys, range(5))
        a.kept(keys, range(5))
        a.stats()  # a's messages are handled in order on its connection; wait until they are in
        b.have(keys, range(10, 15))
        end = time.time() + 10
        orders = []
        while not orders and time.time() < end:
            orders = a.orders()
            time.sleep(0.01)
        assert orders == [("hint", keys[-1], None)], orders
        a.gone(keys)
        st = b.stats()
        assert st["blocks"] == 5 and st["hints"] == 1 and st["forgotten"] == 0, st
        return st
    finally:
        for x in links:
            x.close()
        for c in launch._children:
            c.terminate()
        launch._children.clear()
        shutil.rmtree(tmp, ignore_errors=True)


def _wait_orders(link, n=1, timeout=10.0):
    end = time.time() + timeout
    orders = []
    while len(orders) < n and time.time() < end:
        orders += link.orders()
        time.sleep(0.01)
    return orders


def test_park_over_sockets():
    """The room report, the park order, its report and the drop order through a real master process and links.

    The master gets its settings through the environment `ensure_master` gives it.
    """
    tmp = tempfile.mkdtemp(prefix="kv_pool_launch_")
    path = os.path.join(tmp, "kv_pool.addr")
    log = os.path.join(tmp, "master.log")
    links = []
    try:
        addr = launch.ensure_master(
            path, timeout=60.0, log=log, settings=dict(TRTLLM_KV_POOL_HOST_FREE="0.05,0.30")
        )
        # Each rank says whether its role lends room and what it was started with. The generation rank was started
        # with another value than the master: the master's log says so.
        ctx = RankLink(
            addr,
            "ctx0",
            node="n0",
            host_slots=256,
            lends=True,
            settings=dict(TRTLLM_KV_POOL_GPU_ROOM="", TRTLLM_KV_POOL_HOST_FREE="0.05, 0.30"),
        )
        gen = RankLink(
            addr, "gen0", node="n1", lends=False, settings=dict(TRTLLM_KV_POOL_GPU_ROOM="none")
        )
        links += [ctx, gen]
        with open(log) as fh:
            text = fh.read()
        assert "GPU room lent by 'ctx', host memory keeps 5.00% to 30.00%" in text
        warnings = [line for line in text.splitlines() if "WARNING" in line]
        assert len(warnings) == 1 and "gen0" in warnings[0], warnings
        assert "TRTLLM_KV_POOL_GPU_ROOM is none on the rank" in warnings[0], warnings
        # the generation rank pushes a chain of 250 blocks into the context rank's host memory: 6 slots stay free
        keys = [i.to_bytes(2, "little") * 8 for i in range(250)]
        gen.have(keys, range(250))
        gen.kept(keys, range(250), kid=1)
        gen.leaving(keys[-1], 1, 1, keys, range(250))
        (push,) = _wait_orders(gen)
        assert push[0] == PUSH and sum(len(hs) for _, _, hs in push[5]) == 250
        gen.pushed(push[1], True)
        assert _wait_orders(gen) == [(LET_GO, keys[-1], 1, 1)]
        # Host memory is below its low mark (13 of 256 slots), but no rank has reported spare room: the master drops
        # the oldest blocks, the end of the chain first, until the high mark (77) is reached.
        st = gen.stats()
        assert st["host_evicted"] == 71 and st["host_free"] == 77 and st["park_orders"] == 0, st
        # With spare room on the context rank the next blocks are parked there instead.
        ctx.room(1000, 900, 500, lent=0)
        more = [(1000 + i).to_bytes(2, "little") * 8 for i in range(70)]
        gen.have(more, range(300, 370))
        gen.kept(more, range(300, 370), kid=2)
        gen.leaving(more[-1], 2, 1, more, range(300, 370))
        (push,) = _wait_orders(gen)
        gen.pushed(push[1], True)
        (park,) = _wait_orders(ctx)
        _, pid, named, parts = park
        assert (
            0.0 < ctx.park_waited(pid) < 10.0 and ctx.park_waited(pid) == 0.0
        )  # how long the order waited here
        assert (
            park[0] == PARK
            and len(named) == 70
            and parts[0][0] == ctx.rank
            and len(parts[0][1]) == 70
        )
        assert set(named) == set(keys[109:179]), "not the oldest blocks at rest in host memory"
        ctx.parked(pid, True, range(500, 570), kid=42)
        st = ctx.stats()
        assert st["parked"] == 70 and st["parked_now"] == 70 and st["host_free"] == 77, st
        assert st["lent"] == {ctx.rank: 70} and st["spare"] == {ctx.rank: 430}, st
        # a request on the context rank itself: the first 109 blocks from host memory, the parked ones from its own GPU
        lease, n, src, kind, slot, _, _ = ctx.acquire(keys)
        assert n == 179 and (src == ctx.rank).all()
        assert (kind[:109] == ON_HOST).all() and (kind[109:] == ON_GPU).all()
        assert sorted(slot[109:].tolist()) == list(range(500, 570))
        ctx.have(keys[:179], range(179))
        ctx.read_done(lease)
        assert _wait_orders(ctx) == [(DROP, 42)]
        ctx.leaving(named[-1], 42, 1, named, range(500, 570))
        assert _wait_orders(ctx) == [(LET_GO, named[-1], 42, 1)]
        st = ctx.stats()
        assert (
            st["parked_taken"] == 70
            and st["parked_now"] == 0
            and st["drop_orders"] == 1
            and not st["lent"]
        ), st
        assert st["forgotten"] == 71 and st["blocks"] == 179 + 70
        names = (
            "park_orders",
            "parked",
            "parked_taken",
            "drop_orders",
            "host_evicted",
            "host_free",
        )
        return {k: st[k] for k in names}
    finally:
        for x in links:
            x.close()
        for c in launch._children:
            c.terminate()
        launch._children.clear()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    print(test_launch())
    print(test_park_over_sockets())
