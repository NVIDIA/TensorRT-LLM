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
"""A rank's connection to the master when the rank's page manager picks the slots.

The rank tells the master what it holds (`have`, `kept`, `gone`), what it did (`read_done`, `pushed`, `parked`) and
how much room its GPU has (`room`) with one-way messages and never waits. The master's orders arrive on a reader
thread, which only queues them; the executor thread takes them with `orders()` at its next poll. `acquire` and
`peers` are calls with an answer; any thread may make them. Nothing in here touches the page manager.
"""

import collections
import itertools
import threading
import time
from multiprocessing import current_process
from multiprocessing.connection import Client

import numpy as np


def no_delay(conn):
    """Send small writes at once.

    A message goes out as a header and a body; without this the body waits for the acknowledgement of the header, which
    the other side delays by 40 ms.
    """
    import socket

    try:
        s = socket.fromfd(conn.fileno(), socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        finally:
            s.close()
    except OSError:
        pass


class RankLink:
    def __init__(
        self,
        address,
        name,
        node="",
        host_slots=0,
        info=None,
        authkey=None,
        timeout=30.0,
        lends=None,
        settings=None,
    ):
        """`lends`: whether this rank's role lends spare GPU room (None: not said).

        `settings`: the pool settings this rank was started with that the master has too, by name; the master says in
        its log when they differ.
        """
        if len(address) == 3:
            host, port, authkey = address
            address = (host, port)
        self._conn = Client(
            tuple(address), authkey=current_process().authkey if authkey is None else authkey
        )
        no_delay(self._conn)
        self._lock = threading.Lock()
        self._orders = collections.deque()
        self._park_at = {}  # park order that has arrived and was not taken yet -> when it arrived
        self._waiting = {}  # call number -> [event, answer]
        self._abandoned = (
            set()
        )  # acquire calls nobody waits for any more: their lease is returned on arrival
        self._seq = itertools.count(1)
        self.timeout = float(timeout)
        self.closed = False
        threading.Thread(target=self._read, name="kv_pool_link", daemon=True).start()
        self.rank = self.call(
            "m_attach",
            name=name,
            node=node,
            host_slots=int(host_slots),
            info=info,
            lends=lends,
            settings=settings,
        )

    def _send(self, msg):
        """Send, or drop the message if the master is gone. Never raises: callers are on the executor thread."""
        if self.closed:
            return False
        try:
            with self._lock:
                self._conn.send(msg)
            return True
        except (OSError, ValueError):
            self.closed = True
            return False

    def _read(self):
        while True:
            try:
                msg = self._conn.recv()
            except (EOFError, OSError):
                self.closed = True
                for w in list(self._waiting.values()):
                    w[0].set()
                return
            if msg[0] == "orders":
                now = time.monotonic()
                for order in msg[1]:
                    if order[0] == "park":
                        self._park_at[order[1]] = now
                self._orders.extend(msg[1])
            elif msg[0] == "reply":
                w = self._waiting.get(msg[1])
                if w is not None:
                    w[1] = msg[2]
                    w[0].set()
                elif msg[1] in self._abandoned:
                    # the caller gave up waiting for this acquire: give the lease back at once
                    self._abandoned.discard(msg[1])
                    try:
                        self.read_done(msg[2][0])
                    except Exception:  # noqa: BLE001, S110 - the lease ends by itself
                        pass

    def call(self, op, timeout=None, **args):
        """A call with an answer. Raises if the master does not answer in time or reports an error."""
        seq = next(self._seq)
        w = [threading.Event(), None]
        self._waiting[seq] = w
        try:
            if not self._send((op, seq, args)):
                raise ConnectionError("the KV pool master is gone")
            if not w[0].wait(self.timeout if timeout is None else timeout) or (
                self.closed and w[1] is None
            ):
                if op == "m_acquire":
                    self._abandoned.add(seq)
                raise TimeoutError(f"the KV pool master did not answer {op}")
        finally:
            self._waiting.pop(seq, None)
            if w[1] is not None and seq in self._abandoned:
                # the answer came between the timeout and here
                self._abandoned.discard(seq)
                self.read_done(w[1][0])
        if isinstance(w[1], BaseException):
            raise w[1]
        return w[1]

    # ------------------------------------------------------------- one-way
    def have(self, keys, slots, first=0, sums=None, ref=None):
        if keys:
            self._send(
                (
                    "m_have",
                    None,
                    dict(
                        rank=self.rank,
                        keys=keys,
                        slots=np.asarray(slots, np.int64),
                        first=int(first),
                        sums=sums,
                        ref=ref,
                    ),
                )
            )

    def chain_put(self, ref, keys):
        """Context rank: the whole chain of request `ref`, known from its prompt alone."""
        if keys:
            self._send(("m_chain_put", None, dict(ref=ref, keys=keys)))

    def took(self, ref, keys, slots, sums=None):
        """Generation rank: the blocks of request `ref` it received are in these slots of its GPU."""
        if keys:
            self._send(
                (
                    "m_took",
                    None,
                    dict(
                        rank=self.rank,
                        ref=ref,
                        keys=keys,
                        slots=np.asarray(slots, np.int64),
                        sums=sums,
                    ),
                )
            )

    def chain(self, ref, n):
        """Ask for the keys of the first `n` blocks of the chain of request `ref`. The answer comes as an order."""
        self._send(("m_chain", None, dict(rank=self.rank, ref=ref, n=int(n))))

    def checked(self, ok, bad):
        """Check mode: this rank compared blocks it loaded with their checksums."""
        self._send(("m_checked", None, dict(rank=self.rank, ok=int(ok), bad=int(bad))))

    def kept(self, keys, slots, kid=None):
        if keys:
            self._send(
                (
                    "m_kept",
                    None,
                    dict(rank=self.rank, keys=keys, slots=np.asarray(slots, np.int64), kid=kid),
                )
            )

    def gone(self, keys):
        if keys:
            self._send(("m_gone", None, dict(rank=self.rank, keys=keys)))

    def leaving(self, end_key, kid, ask, keys, slots):
        self._send(
            (
                "m_leaving",
                None,
                dict(
                    rank=self.rank,
                    end=end_key,
                    kid=kid,
                    ask=ask,
                    keys=keys,
                    slots=np.asarray(slots, np.int64),
                ),
            )
        )

    def pushed(self, tid, ok, void=False):
        self._send(("m_pushed", None, dict(tid=int(tid), ok=bool(ok), void=bool(void))))

    def room(self, total, free, spare, lent=None):
        """This rank's GPU room.

        `total` slots, `free` of them free now, `spare` of the free ones lent to the pool, and `lent` slots that
        parked keepers hold now.
        """
        self._send(
            (
                "m_room",
                None,
                dict(
                    rank=self.rank,
                    total=int(total),
                    free=int(free),
                    spare=int(spare),
                    lent=None if lent is None else int(lent),
                ),
            )
        )

    def parked(self, pid, ok, slots=None, kid=None):
        """The answer to park order `pid`.

        Keeper `kid` holds its blocks in these GPU slots, one per key of the order, or (`ok` false) nothing was copied.
        `kid` is None if no keeper was made.
        """
        self._send(
            (
                "m_parked",
                None,
                dict(
                    rank=self.rank,
                    pid=int(pid),
                    ok=bool(ok),
                    slots=None if slots is None else np.asarray(slots, np.int64),
                    kid=kid,
                ),
            )
        )

    def read_done(self, lease):
        if lease:
            self._send(("m_read_done", None, dict(lease=int(lease))))

    # ----------------------------------------------------------- with answer
    def acquire(self, keys):
        """Where the leading blocks of `keys` are.

        Returns (lease, n, ranks, kinds, slots, seconds the lease lasts, checksums or None).
        """
        return self.call("m_acquire", rank=self.rank, keys=keys)

    def peers(self, skip=()):
        """Rank -> what was given at attach (name, node, info) for every rank the master knows, except `skip`."""
        return self.call("m_peers", skip=list(skip))

    def stats(self):
        return self.call("m_stats")

    def orders(self):
        """Orders of the master for this rank since the last call."""
        out = []
        while self._orders:
            out.append(self._orders.popleft())
        return out

    def park_waited(self, pid):
        """Seconds since park order `pid` arrived here, for the rank that takes it now; 0.0 if it is not known."""
        at = self._park_at.pop(pid, None)
        return 0.0 if at is None else time.monotonic() - at

    def close(self):
        self._conn.close()
