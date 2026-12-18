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
"""The arenas a rank's node's host daemons lend, mapped by the rank (opt-in: TRTLLM_ATRIUM_HOSTD_SHARED=1, caps.SWITCHES:
a rank whose pages hold whole KV heads; the daemon's part: atrium/hostd/shared.py).

A host daemon's arena is read over the NIC, from its own node too: it has no fabric export. A daemon started with
``--shared`` keeps it on a memfd and lends it (protocol CAP_HOSTD_SHARED, its socket's name); a rank that declares
CAP_MAPS_HOSTD_SHARED gets, in READY, each such arena of its node with ``shared`` {socket, boot}. Then, on its pool
thread and off any landing's way, one step per pump (the pool thread wakes itself for the next one):

1. it connects to the daemon's socket and, at a later pump (the daemon serves it from its own loop; at most
   ``WAIT_S``), takes the descriptor it sent (platform/sharedmem.py ``connect``, ``receive``), checking the header's
   boot against the READY's: a daemon that restarted since lends another memfd, which the next READY names;
2. it maps the file read-only (``map_readonly``: refused unless its size is sealed and holds the arena) and builds the
   arena's slot store on that mapping (the carving of READY's entry, as for a FABRIC import);
3. it registers the mapping with CUDA (``cudaHostRegister``, portable and mapped, read-only where the device supports
   it), one piece per pump, pieces of at most ``PIECE`` bytes cut where no copy's range crosses (a range of a copy is
   within one registration): the pool regions of a split carving, multiples of the chunk of a unified one. The time is
   reported (lat ``hostd_shared_register_ms``) and the pinned bytes counted (``hostd_shared_pinned_bytes``).

Once every piece is registered the arena is a ``SHARED_ARENA`` to the transport table (stores.py ``_source``): reads
from it are copy-engine copies over C2C, as from the rank's own arena. Writes into it stay NIC writes (the mapping is
read-only; as a destination it is a ``HOSTD_ARENA``). Any failure (no connection: another network namespace, another
user; another boot; a file not sealed or too small; a registration refused) undoes what was done and leaves the
arena to the NIC, as without the switch, counted ``hostd_shared_fallback_<reason>`` and logged; it is not tried again
under that boot.

Lifetime. A mapping is labelled with the daemon's boot. It is retired when a READY names another boot for the arena
or no longer lends it (``replaced``), and when the daemon's connection ends (``daemon_gone``: it exited; the memfd's
pages outlive it while mapped, and a restarted daemon sizes its new arena from its NUMA node's free memory before its
hello, so the rank lets them go without waiting for that READY). A retired mapping is closed (unregistered, unmapped)
only once the landings and moves in flight when it was retired have ended: the retired-import rule (stores.py
``_close_retired``). The daemon's arena never shrinks while mapped: its size is sealed.

The CUDA side is the backend's (``shared_arena_io``, a test backend's), else ``CudaHostIO``."""

import bisect
import os
import time
from typing import Dict, List, Optional

from ...platform import sharedmem
from ...service import protocol as P

__all__ = ["CudaHostIO", "PIECE", "SharedArenas", "pieces"]

#: the largest piece registered in one call (about 0.03 s per 8 GiB measured): one per pump
PIECE = 8 << 30
#: how often a mapped arena's daemon connection is looked at (s)
WATCH_S = 0.05
#: how long a daemon may take to send its descriptor once connected (s; its loop serves it every 10 ms)
WAIT_S = 10.0


def pieces(cuts: List[int], used: int, piece: Optional[int] = None) -> List[tuple]:
    """[(offset, bytes)] covering [0, used) of a mapping, each ending at one of ``cuts`` (offsets no copy's range
    crosses) and of at most ``piece`` bytes (default PIECE) unless no cut comes earlier: a pool region of a split
    carving larger than that is one piece."""
    piece = PIECE if piece is None else int(piece)
    cuts = sorted({int(c) for c in cuts if 0 < int(c) < int(used)} | {int(used)})
    out, at = [], 0
    while at < used:
        i = bisect.bisect_right(cuts, at + int(piece)) - 1
        end = cuts[i] if i >= 0 and cuts[i] > at else cuts[bisect.bisect_right(cuts, at)]
        out.append((at, end - at))
        at = end
    return out


class CudaHostIO:
    """The CUDA side on a ``KvcmBackend`` ``be``: a range of this process's memory registered with CUDA (portable and
    mapped; read-only where the device supports it, as a read-only mapping needs) and the slot store of a mapped
    arena. A test backend provides the same calls (``shared_arena_io``)."""

    def __init__(self, be):
        from cuda.bindings import runtime as rt

        self.rt, self.be = rt, be
        self.flags = rt.cudaHostRegisterPortable | rt.cudaHostRegisterMapped
        attr = getattr(rt.cudaDeviceAttr, "cudaDevAttrHostRegisterReadOnlySupported", None)
        ro = getattr(rt, "cudaHostRegisterReadOnly", None)
        if attr is not None and ro is not None:
            err, ok = rt.cudaDeviceGetAttribute(attr, int(be.device))
            if err == rt.cudaError_t.cudaSuccess and ok:
                self.flags |= ro

    def register(self, addr: int, nbytes: int) -> None:
        (err,) = self.rt.cudaHostRegister(int(addr), int(nbytes), self.flags)
        if err != self.rt.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaHostRegister of {int(nbytes)} bytes: {err}")

    def unregister(self, addr: int) -> None:
        self.rt.cudaHostUnregister(int(addr))

    def store(self, arena: dict, base: int) -> tuple:
        """(store, bytes its carving uses, the offsets no copy's range crosses) of READY's arena entry ``arena`` on a
        mapping at ``base``: carved like a FABRIC import of a whole-head arena (backend.arena_store)."""
        from ...mover.slots import SlotStore

        chunk = int((arena.get("unified") or {}).get("chunk", 0))
        store, used = SlotStore.host_like(self.be.layout, int(base), {int(k): int(v) for k, v in
                                                                     arena["num_slots"].items()},
                                          owner=str(arena.get("owner", arena.get("idx"))), unified=chunk)
        if chunk:  # (a range is one block's pool: within a chunk of lcm(page bytes))
            return store, used, list(range(chunk, used, chunk))
        cuts = set()
        for lg, pools in store.groups.items():
            for addr, slot_bytes in pools:  # (a run of slots stays in its pool's region)
                cuts.update((addr - int(base), addr - int(base) + slot_bytes * int(store.num_slots.get(lg, 0))))
        return store, used, sorted(cuts)


class _Map:
    """One arena's mapping: its READY entry and boot, the daemon's connection, the mapping, its store and pieces."""

    __slots__ = ("idx", "boot", "socket", "entry", "conn", "base", "size", "store", "used", "pieces", "done", "t0",
                 "reg_s", "stage")

    def __init__(self, idx: int, entry: dict):
        self.idx, self.entry = int(idx), entry
        sh = entry["shared"]
        self.socket, self.boot = str(sh["socket"]), sh.get("boot")
        self.size = int(entry["size"])
        self.conn = self.store = None
        self.base = self.used = self.done = 0
        self.pieces: List[tuple] = []
        self.t0 = self.reg_s = 0.0
        self.stage = "connect"  # (what a failure now is counted as: connect, wait, map, store, register)


class SharedArenas:
    """The rank's mappings of its node's lent host daemon arenas (module docstring). ``rank``: the AtriumRank (its
    ``node``, ``counters``, ``lat``, ``ch``, ``be``, ``_retire_mapping``, ``_log``)."""

    def __init__(self, rank, env=None):
        env = os.environ if env is None else env
        caps = rank.cfg.caps
        self.rank = rank
        self.on = ((env.get("TRTLLM_ATRIUM_HOSTD_SHARED", "0") or "0").strip() == "1"
                   and (caps is None or caps.maps_shared_arenas))
        self.maps: Dict[int, _Map] = {}  # arena index -> its mapping, registered: a SHARED_ARENA
        self.todo: List[_Map] = []  # mappings under way, in order
        self.tried: Dict[tuple, str] = {}  # (arena index, boot) -> why it fell back (not tried again)
        self.io = None
        self._t_watch = 0.0

    # ------------------------------------------------------------------------------ the rank's hooks
    def declare(self, caps: dict) -> None:
        """The hello's capabilities: CAP_MAPS_HOSTD_SHARED where the switch engages."""
        if self.on:
            caps[P.CAP_MAPS_HOSTD_SHARED] = True

    def mapped(self, idx: int) -> bool:
        """Arena ``idx`` is mapped and registered here (stores._source: a SHARED_ARENA)."""
        return idx in self.maps

    def store(self, idx: int):
        return self.maps[idx].store

    def busy(self) -> bool:
        """Work for ``pump``: a mapping under way, or mapped arenas whose daemons are watched."""
        return bool(self.todo or self.maps)

    def on_ready(self, arenas: dict) -> None:
        """READY (before the rank takes its arenas): retires the mappings it no longer names under their boot, drops
        the mappings under way that it does not, and starts one for each lent arena of this node not mapped yet."""
        if not self.on:
            return
        want = {}
        for idx, a in arenas.items():
            sh = a.get("shared")
            if sh and sh.get("socket") and int(a.get("node", -1)) == self.rank.node and not a.get("gang"):
                want[int(idx)] = a
        for idx, m in list(self.maps.items()):
            if (want.get(idx) or {}).get("shared", {}).get("boot") != m.boot:
                self.retire(idx, "replaced")
        for m in list(self.todo):
            if (want.get(m.idx) or {}).get("shared", {}).get("boot") != m.boot:
                self._undo(m)
                self.todo.remove(m)
                self.rank.counters["hostd_shared_dropped_under_way"] += 1
        going = {m.idx for m in self.todo}
        for idx, a in sorted(want.items()):
            if idx in self.maps or idx in going or (idx, a["shared"].get("boot")) in self.tried:
                continue
            self.todo.append(_Map(idx, a))
        if self.todo:
            self.rank.ch.wake()

    def pump(self, now: float) -> None:
        """(pool thread, every pump while ``busy``) One step of the first mapping under way; the daemons of the mapped
        arenas looked at every WATCH_S."""
        if self.todo:
            self._step(self.todo[0], now)
            if self.todo and self.todo[0].stage != "wait":
                # (the next step at the next pump, after the messages that came meanwhile; a descriptor the daemon has
                # not sent yet is looked for at the pool thread's own pace, never in a loop)
                self.rank.ch.wake()
        if self.maps and now >= self._t_watch:
            self._t_watch = now + WATCH_S
            for idx, m in list(self.maps.items()):
                if sharedmem.closed(m.conn):
                    self.retire(idx, "daemon_gone")

    def retire(self, idx: int, why: str) -> None:
        """The mapping of arena ``idx`` is no longer read from (no SHARED_ARENA): closed once the landings and moves in
        flight now have ended (stores._retire_mapping)."""
        m = self.maps.pop(idx)
        if why == "daemon_gone":
            self.tried[(idx, m.boot)] = why  # (that process lends nothing more: a READY under its boot maps nothing)
        self.rank.counters[f"hostd_shared_retired_{why}"] += 1
        self.rank.counters["hostd_shared_mapped"] = len(self.maps)
        self.rank._log("info", f"host daemon arena {idx}'s mapping (boot {m.boot}) retired: {why}; closed once quiet")
        self.rank._retire_mapping(("shared", idx), m.store, (m.entry.get("owner"), m.boot),
                                  lambda m=m: self._close(m))

    # ------------------------------------------------------------------------------ the steps
    def _io(self):
        if self.io is None:
            make = getattr(self.rank.be, "shared_arena_io", None)
            self.io = make() if make is not None else CudaHostIO(self.rank.be)
        return self.io

    def _step(self, m: _Map, now: float) -> None:
        try:
            if m.conn is None:
                m.t0, m.conn, m.stage = now, sharedmem.connect(m.socket), "wait"
            elif m.stage == "wait":
                self._open(m, now)
            else:
                off, n = m.pieces[m.done]
                t = time.perf_counter()
                self._io().register(m.base + off, n)
                m.reg_s += time.perf_counter() - t
                m.done += 1
                self.rank.counters["hostd_shared_pinned_bytes"] += n
        except Exception as exc:  # noqa: BLE001 - this arena stays NIC-only; the rank goes on
            return self._fall_back(m, exc)
        if m.stage == "register" and m.done == len(m.pieces):
            self.todo.remove(m)
            self.maps[m.idx] = m
            c = self.rank.counters
            c["hostd_shared_mapped"] = len(self.maps)
            c["hostd_shared_maps_made"] += 1
            self.rank.lat["hostd_shared_register_ms"].add(m.reg_s * 1e3)
            self.rank._log("info", f"host daemon arena {m.idx} ({m.entry.get('owner')}, boot {m.boot}) mapped and "
                                   f"registered: {m.used / 2**30:.1f} GiB in {len(m.pieces)} pieces, registration "
                                   f"{m.reg_s:.2f} s, {now - m.t0:.2f} s from its READY step; read over C2C")

    def _open(self, m: _Map, now: float) -> None:
        """Step 1 and 2: the descriptor under the READY's boot (none sent yet: a later pump), the read-only mapping,
        the store and the pieces."""
        got = sharedmem.receive(m.conn)
        if got is None:
            if now - m.t0 > WAIT_S:
                raise TimeoutError(f"{m.socket}: no descriptor in {WAIT_S:g} s")
            return
        fd, header = got
        m.stage = "map"
        try:
            if header.get("boot") != m.boot:
                raise _Refused("boot", f"the daemon lends boot {header.get('boot')!r}, READY names {m.boot!r}")
            if int(header.get("size", 0)) < m.size:
                raise _Refused("size", f"the daemon lends {header.get('size')} bytes, READY names {m.size}")
            m.base = sharedmem.map_readonly(fd, m.size)
        finally:
            os.close(fd)  # (the mapping keeps the pages)
        m.stage = "store"
        m.store, m.used, cuts = self._io().store(m.entry, m.base)
        if m.used > m.size:
            raise _Refused("carve", f"its carving needs {m.used} bytes of {m.size}")
        m.pieces, m.stage = pieces(cuts, m.used), "register"

    def _fall_back(self, m: _Map, exc: Exception) -> None:
        why = exc.why if isinstance(exc, _Refused) else m.stage
        self._undo(m)
        self.todo.remove(m)
        self.tried[(m.idx, m.boot)] = why
        self.rank.counters[f"hostd_shared_fallback_{why}"] += 1
        self.rank._log("warning", f"host daemon arena {m.idx} ({m.entry.get('owner')}) not mapped ({why}: {exc!r}): "
                                  f"read over the NIC")

    def _undo(self, m: _Map) -> None:
        """What a mapping under way did, undone (nothing reads it yet)."""
        self._close(m)

    def _close(self, m: _Map) -> None:
        """Unregisters the pieces, unmaps, closes the daemon's connection (a retired mapping: once quiet)."""
        io = self.io
        for off, n in m.pieces[:m.done]:
            try:
                io.unregister(m.base + off)
            except Exception as exc:  # noqa: BLE001 - logged; the unmap below goes on
                self.rank._log("warning", f"cudaHostUnregister of arena {m.idx}'s piece at {off}: {exc!r}")
            self.rank.counters["hostd_shared_pinned_bytes"] -= n
        m.done = 0
        if m.base:
            sharedmem.unmap(m.base, m.size)
            m.base = 0
        if m.conn is not None:
            m.conn.close()
            m.conn = None


class _Refused(OSError):
    """A lent arena this rank does not map, and why (its counter's name)."""

    def __init__(self, why: str, text: str):
        super().__init__(text)
        self.why = why
