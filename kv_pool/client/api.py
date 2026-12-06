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
"""The pool as a ctx or gen rank sees it.

    pool = KvPool(address, rank=3, node="n0", nslots=41220, mover=my_mover)
    lease = pool.acquire(keys)          # returns at once; lease.wait_granted() / lease.ready()
    fresh = pool.reserve(lease, 12)     # slots for KV about to be computed
    pool.publish(lease, new_keys, fresh, depth_of_first)
    pool.release(lease)

Nothing here waits for bytes. `acquire` sends one message and returns; the answer and the transfers it starts are
handled on the pool's own threads. `publish`, `adopt` and `release` are one-way messages.
"""

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from multiprocessing import current_process
from multiprocessing.connection import Client

import numpy as np


class Lease:
    """What one request holds on one rank."""

    def __init__(self, pool, n_keys):
        self.pool = pool
        self.n_keys = n_keys
        self._grant = Future()
        self._left = None  # tasks this lease still waits for

    def _set(self, grant):
        self._left = set(int(t) for t in np.unique(grant.wait) if t) - self.pool._done
        self._grant.set_result(grant)

    def granted(self):
        """True once the master has answered."""
        return self._grant.done()

    def wait_granted(self, timeout=None):
        return self._grant.result(timeout)

    @property
    def lid(self):
        return self._grant.result().lease

    @property
    def n(self):
        """Leading blocks of the chain that this lease got."""
        return self._grant.result().n

    @property
    def slots(self):
        return self._grant.result().slots

    def ready(self):
        """True once the bytes of every granted block are in its slot."""
        if not self._grant.done():
            return False
        self._left -= self.pool._done
        return not self._left


class KvPool:
    def __init__(
        self,
        address,
        rank,
        node,
        nslots,
        mover,
        low=0.05,
        high=0.10,
        workers=4,
        authkey=None,
        where=None,
    ):
        self.rank = rank
        self.mover = mover
        if len(address) == 3:
            host, port, authkey = address
            address = (host, port)
        self._conn = Client(
            tuple(address), authkey=current_process().authkey if authkey is None else authkey
        )
        self._send_lock = threading.Lock()
        self._pending = {}
        self._seq = 0
        self._done = set()  # finished tasks that brought blocks to this rank
        self._work = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="kv_pool_mover")
        self._reader = threading.Thread(target=self._read, name="kv_pool_reader", daemon=True)
        self._reader.start()
        self.arena = self._call(
            "attach_gpu", dict(rank=rank, node=node, nslots=nslots, low=low, high=high, where=where)
        ).result()
        self.moved_tasks = 0

    # ---------------------------------------------------------------- wire
    def _call(self, op, args, reply=True):
        fut = None
        with self._send_lock:
            seq = None
            if reply:
                self._seq += 1
                seq = self._seq
                fut = Future()
                self._pending[seq] = fut
            self._conn.send((op, seq, args))
        return fut

    def _read(self):
        while True:
            try:
                msg = self._conn.recv()
            except (EOFError, OSError):
                return
            if msg[0] == "reply":
                fut = self._pending.pop(msg[1])
                if isinstance(msg[2], Exception):
                    fut.set_exception(msg[2])
                else:
                    fut.set_result(msg[2])
            elif msg[0] == "tasks":
                for t in msg[1]:
                    self._work.submit(self._run, t)

    def _run(self, task):
        self.mover.execute(task)
        self._done.add(task.tid)
        self.moved_tasks += 1
        self._call("done", dict(tid=task.tid), reply=False)

    # --------------------------------------------------------------- calls
    def arenas(self):
        return self._call("arenas", {}).result()

    def lookup(self, keys):
        return self._call("lookup", dict(keys=keys)).result()

    def acquire(self, keys):
        lease = Lease(self, len(keys))
        fut = self._call("acquire", dict(rank=self.rank, keys=keys))

        def on_grant(f):
            grant = f.result()
            lease._set(grant)
            for t in grant.tasks:
                self._work.submit(self._run, t)

        fut.add_done_callback(on_grant)
        return lease

    def reserve(self, lease, count):
        return self._call("reserve", dict(lease=lease.lid, count=count)).result()

    def publish(self, lease, keys, slots, depths):
        self._call(
            "publish",
            dict(lease=lease.lid, keys=keys, slots=np.asarray(slots), depths=depths),
            reply=False,
        )

    def adopt(self, lease, src_lid, keys, slots):
        self._call(
            "adopt",
            dict(lease=lease.lid, src_lease=src_lid, keys=keys, slots=np.asarray(slots)),
            reply=False,
        )

    def release(self, lease):
        self._call("release", dict(lease=lease.lid), reply=False)

    def stats(self):
        return self._call("stats", {}).result()

    def close(self):
        self._work.shutdown(wait=True)
        self._conn.close()
