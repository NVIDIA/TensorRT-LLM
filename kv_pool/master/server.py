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
"""The master as a process.

One connection per rank and per node agent. A message is `(op, seq, args)`. Calls with `seq is None` get no reply
(publish, adopt, release, done). Replies are `("reply", seq, result)`. Transfer tasks that a rank has to carry out
arrive on its connection as `("tasks", [Task, ...])`, at any time.

The master of the ranks whose page manager picks the slots (`Mirror`, the `m_` calls) takes two settings from its
environment, which it inherits from the rank that starts it:

- `TRTLLM_KV_POOL_GPU_ROOM` = `ctx` (default) | `all` | `none`: which ranks lend spare GPU room. The ranks decide
  that themselves; the master only needs to know `none`, with which it parks nothing and keeps no margin in host
  memory.
- `TRTLLM_KV_POOL_HOST_FREE` = `low,high` (default `0.01,0.02`): the marks of free host slots, as shares.

Every rank reads the same two settings for itself, so they have to be the same on every server of a deployment. A
rank says at `m_attach` what it was started with and whether its role lends room; the master logs a warning for a
rank whose values differ from its own, and keeps the margin of host memory only while a rank that lends is attached.

Run:  python -m kv_pool.master.server --host 0.0.0.0 --port 50077 [--address-file PATH]
"""

import argparse
import json
import os
import secrets
import socket
import tempfile
import threading
import time
import traceback
from multiprocessing import current_process
from multiprocessing.connection import Listener

from kv_pool.client.link import no_delay
from kv_pool.master.core import GPU, HOST, Master
from kv_pool.master.mirror import Mirror

# The margin of free host slots is looked at after every message of a rank, and at least this often.
BALANCE_EVERY_S = 0.05


def gpu_room_setting(text=None):
    """'ctx', 'all' or 'none' from `TRTLLM_KV_POOL_GPU_ROOM`."""
    text = (
        os.environ.get("TRTLLM_KV_POOL_GPU_ROOM", "") if text is None else text
    ).strip().lower() or "ctx"
    if text not in ("ctx", "all", "none"):
        raise ValueError(f"TRTLLM_KV_POOL_GPU_ROOM is '{text}'; it has to be ctx, all or none")
    return text


def host_free_setting(text=None):
    """(low, high) shares of free host slots from `TRTLLM_KV_POOL_HOST_FREE`."""
    text = (
        os.environ.get("TRTLLM_KV_POOL_HOST_FREE", "") if text is None else text
    ).strip() or "0.01,0.02"
    try:
        low, high = (float(x) for x in text.split(","))
    except ValueError:
        raise ValueError(
            f"TRTLLM_KV_POOL_HOST_FREE is '{text}'; it has to be two shares, low,high"
        ) from None
    if not 0.0 <= low <= high < 1.0:
        raise ValueError(f"TRTLLM_KV_POOL_HOST_FREE is '{text}'; it needs 0 <= low <= high < 1")
    return low, high


class Server:
    def __init__(self, address, authkey=None, gpu_room=None, host_free=None):
        """`gpu_room` and `host_free` are the two settings as text; None takes them from the environment."""
        self.d = Master()
        self.gpu_room = gpu_room_setting(gpu_room)
        self.host_free = host_free_setting(host_free)
        # ranks whose page manager picks the slots
        self.mirror = Mirror(gpu_room=self.gpu_room != "none", host_free=self.host_free)
        self.links = {}  # such a rank -> (connection, send lock)
        self.names = {}
        self.lock = threading.Lock()
        self.listener = Listener(
            address, authkey=current_process().authkey if authkey is None else authkey
        )
        self.address = self.listener.address
        self.conns = {}  # rank -> (connection, send lock)
        self.info = {}  # arena id -> what a mover needs to reach it
        self.stop = False
        self.t0 = time.monotonic()
        self.calls = 0
        self.busy_s = 0.0

    def now(self):
        return time.monotonic() - self.t0

    def differing_settings(self, settings):
        """What a rank was started with that differs from this master's settings, as text per setting."""
        out = []
        for name, mine, read in (
            ("TRTLLM_KV_POOL_GPU_ROOM", self.gpu_room, gpu_room_setting),
            ("TRTLLM_KV_POOL_HOST_FREE", self.host_free, host_free_setting),
        ):
            text = (settings or {}).get(name)
            if text is None:
                continue
            try:
                theirs = read(str(text))
            except ValueError:
                theirs = text
            if theirs != mine:
                out.append(f"{name} is {theirs} on the rank and {mine} on the master")
        return out

    def serve(self):
        threading.Thread(target=self.tick, name="kv_pool_balance", daemon=True).start()
        while not self.stop:
            try:
                conn = self.listener.accept()
            except Exception:  # noqa: BLE001 - a caller that only probes the port, or fails the handshake
                if self.stop:
                    break
                continue
            no_delay(conn)
            threading.Thread(target=self.handle, args=(conn, threading.Lock()), daemon=True).start()

    def tick(self):
        """Without any message: leases end at their deadline, host memory keeps its margin, the log line appears."""
        while not self.stop:
            time.sleep(BALANCE_EVERY_S)
            try:
                with self.lock:
                    now = self.now()
                    self.mirror._expire(now)
                    self.mirror.balance(now)
                    if self.links:
                        self.maybe_log(now)
                self.send_orders()
            except Exception:  # noqa: BLE001 - the master keeps serving
                traceback.print_exc()

    def close(self):
        self.stop = True
        self.listener.close()

    def send_tasks(self, tasks):
        by_rank = {}
        for t in tasks:
            by_rank.setdefault(t.executor, []).append(t)
        for rank, lst in by_rank.items():
            conn, lock = self.conns[rank]
            with lock:
                conn.send(("tasks", lst))

    def handle(self, conn, send_lock):
        while True:
            try:
                op, seq, a = conn.recv()
            except (EOFError, OSError):
                self.lost(conn)
                return
            t0 = time.perf_counter()
            push = []
            with self.lock:
                now = self.now()
                try:
                    res = self.dispatch(conn, send_lock, op, a, now)
                    if op not in ("lookup", "arenas", "stats") and not op.startswith("m_"):
                        push = self.d.plan(now)
                except Exception as e:  # noqa: BLE001 - reported to the caller and to the log
                    traceback.print_exc()
                    res = e
                self.calls += 1
                self.busy_s += time.perf_counter() - t0
            if seq is not None:
                try:
                    with send_lock:
                        conn.send(("reply", seq, res))
                except OSError:
                    self.lost(conn)
                    return
            if push:
                self.send_tasks(push)
            if op.startswith("m_"):
                self.send_orders()

    def lost(self, conn):
        """A connection ended: if it was a rank's, nothing that rank held can be read any more."""
        with self.lock:
            for rank, (c, _) in list(self.links.items()):
                if c is conn:
                    del self.links[rank]
                    self.mirror.drop_rank(rank)
                    print(f"[{self.now():9.1f}] rank {rank} is gone", flush=True)

    def maybe_log(self, now, every=30.0):
        if now - getattr(self, "_logged", 0.0) < every:
            return
        self._logged = now
        print(
            f"[{now:9.1f}] {self.mirror.summary()} calls={self.calls} busy_s={self.busy_s:.2f}",
            flush=True,
        )

    def send_orders(self):
        """Send every rank the orders made for it.

        Called without the master's lock, so a rank that does not read cannot stop the others. The orders of one rank
        are taken and sent under that rank's send lock, so they arrive in the order they were made.
        """
        for rank, (conn, lock) in list(self.links.items()):
            r = self.mirror.ranks.get(rank)
            if r is None or not r.orders:
                continue
            try:
                with lock:
                    with self.lock:
                        orders = self.mirror.take_orders(rank)
                    if orders:
                        conn.send(("orders", orders))
            except OSError:
                self.lost(conn)

    def dispatch(self, conn, send_lock, op, a, now):
        d = self.d
        if op.startswith("m_"):
            m = self.mirror
            m._expire(now)
            if op == "m_have":
                m.have(
                    a["rank"],
                    a["keys"],
                    a["slots"],
                    now,
                    depth=a.get("first", 0),
                    sums=a.get("sums"),
                    ref=a.get("ref"),
                )
            elif op == "m_chain":
                m.chain(a["rank"], a["ref"], a["n"], now)
            elif op == "m_chain_put":
                m.chain_put(a["ref"], a["keys"])
            elif op == "m_took":
                m.took(a["rank"], a["ref"])
                m.have(a["rank"], a["keys"], a["slots"], now, depth=0, sums=a.get("sums"))
            elif op == "m_kept":
                m.kept(a["rank"], a["keys"], a["slots"], now, kid=a.get("kid"))
            elif op == "m_gone":
                m.gone(a["rank"], a["keys"])
            elif op == "m_leaving":
                m.leaving(a["rank"], a["end"], a["kid"], a["ask"], a["keys"], a["slots"], now)
            elif op == "m_pushed":
                m.pushed(a["tid"], a["ok"], now, void=a.get("void", False))
            elif op == "m_read_done":
                m.read_done(a["lease"])
            elif op == "m_room":
                m.room(a["rank"], a["total"], a["free"], a["spare"], now, lent=a.get("lent"))
            elif op == "m_parked":
                m.parked(a["rank"], a["pid"], a["ok"], a.get("slots"), a.get("kid"), now)
            elif op == "m_acquire":
                lid, n, src, kind, slot, sums = m.acquire(
                    a["rank"], a["keys"], now, sums=True, require_sums=a.get("require_sums", False)
                )
                return lid, n, src, kind, slot, m.lease_s, sums
            elif op == "m_checked":
                m.checked(a["ok"], a["bad"])
            elif op == "m_attach":
                rank = len(self.names)
                self.names[rank] = dict(name=a["name"], node=a.get("node", ""), info=a.get("info"))
                self.links[rank] = (conn, send_lock)
                # a rank that does not say whether its role lends room may lend
                lends = self.gpu_room != "none" and a.get("lends") is not False
                m.add_rank(
                    rank, node=a.get("node", ""), host_slots=a.get("host_slots", 0), lends=lends
                )
                print(
                    f"[{now:9.1f}] rank {rank} attached: {a['name']} on {a.get('node', '')}, "
                    f"{a.get('host_slots', 0)} host slots, lends GPU room: {lends}",
                    flush=True,
                )
                for text in self.differing_settings(a.get("settings")):
                    print(
                        f"[{now:9.1f}] WARNING: rank {rank} ({a['name']}) was started with another setting than "
                        f"this master: {text}. The master's value decides what is parked and dropped, the "
                        f"rank's value whether it lends room; set the same value on every server.",
                        flush=True,
                    )
                return rank
            elif op == "m_peers":
                skip = set(a.get("skip") or ())
                return {r: v for r, v in self.names.items() if r not in skip}
            elif op == "m_stats":
                return dict(
                    m.summary(),
                    ranks={r: v["name"] for r, v in self.names.items()},
                    calls=self.calls,
                    busy_s=round(self.busy_s, 3),
                )
            else:
                raise ValueError(f"unknown op {op}")
            m.balance(now)
            self.maybe_log(now)
            return None
        if op == "acquire":
            return d.acquire(a["rank"], a["keys"], now)
        if op == "reserve":
            return d.reserve(a["lease"], a["count"])
        if op == "publish":
            return d.publish(a["lease"], a["keys"], a["slots"], a["depths"], now)
        if op == "adopt":
            return d.adopt(a["lease"], a["src_lease"], a["keys"], a["slots"], now)
        if op == "release":
            return d.release(a["lease"], now)
        if op == "done":
            return d.done(a["tid"], now)
        if op == "lookup":
            return d.lookup(a["keys"])
        if op == "attach_gpu":
            aid = d.add_arena(
                GPU, a["node"], rank=a["rank"], nslots=a["nslots"], low=a["low"], high=a["high"]
            )
            self.conns[a["rank"]] = (conn, send_lock)
            self.info[aid] = dict(
                kind=GPU, node=a["node"], rank=a["rank"], nslots=a["nslots"], where=a.get("where")
            )
            return aid
        if op == "attach_host":
            aid = d.add_arena(HOST, a["node"], nslots=a["nslots"])
            self.info[aid] = dict(
                kind=HOST, node=a["node"], rank=None, nslots=a["nslots"], where=a.get("where")
            )
            return aid
        if op == "arenas":
            return dict(self.info)
        if op == "stats":
            return dict(
                d.stats,
                calls=self.calls,
                busy_s=self.busy_s,
                blocks=len(d.key2id),
                tasks=len(d.tasks),
                leases=len(d.leases),
                free={x.aid: x.free for x in d.arenas},
            )
        if op == "shutdown":
            self.close()
            return True
        raise ValueError(f"unknown op {op}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=50077)
    ap.add_argument(
        "--address-file", required=True, help="private rendezvous file shared by this job"
    )
    a = ap.parse_args()
    key = secrets.token_bytes(32)
    srv = Server((a.host, a.port), authkey=key)
    print(
        f"KV pool master: GPU room lent by '{srv.gpu_room}', host memory keeps {srv.host_free[0]:.2%} to "
        f"{srv.host_free[1]:.2%} of its slots free",
        flush=True,
    )
    directory = os.path.dirname(os.path.abspath(a.address_file))
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as fh:
        host = os.environ.get("TRTLLM_KV_POOL_ADVERTISE_HOST") or socket.gethostname()
        json.dump([host, srv.address[1], key.hex()], fh)
    os.replace(fh.name, a.address_file)
    srv.serve()


if __name__ == "__main__":
    main()
