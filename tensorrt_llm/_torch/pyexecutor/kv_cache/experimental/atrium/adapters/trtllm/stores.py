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
"""The rank's stores and paths (part of ``AtriumRank``): the slot store of a source or destination (its own GPU pools,
a peer's GPU pools, a host arena), whether a source or destination is reached over the NIC or by the copy engines, and
the NIC transfers' warm-up, polling and draining. A mixin of ``rank.AtriumRank``: it uses the rank's state (``be``,
``ch``, ``arenas``, ``locs``, ``host_locs``, ``node``, ``gen_nodes``, ...).

Which path a source or destination takes is one table (transport.py), asked through ``_transport``: the source's
kind and its relation to this rank (``_source``) give the path; ``_needs_nic``, ``_via_nic``, ``_gpu_via_nic`` and
``_path`` (the counters' names) only read it.

Fabric handles (a host arena's, a peer GPU's pools) import only inside one NVLink fabric domain. When the directory
knows the domains (the participants' hellos declared them: ``platform`` ``fabric``), the READY gives each location and
arena its domain, and anything of another domain is read and written over the NIC: GPUDirect RDMA for a GPU's pools
(every rank registers them with its NIC agent), the NIC for a host arena. Without the domains everything is one domain,
as before. A host daemon's arena has no fabric export at all: it is read and written over the NIC from every node, its
own included, unless its daemon lends it and this rank mapped it (TRTLLM_ATRIUM_HOSTD_SHARED=1, hostdshared.py): then
this rank reads it over C2C (a SHARED_ARENA) and still writes it over the NIC.

Owner boots (opt-in, TRTLLM_ATRIUM_OWNER_BOOT=1: the rank declares owner_boot, service/ownerboots.py). Every handle of another process's memory carries
the boot of the process it maps: a peer GPU's (FABRIC import or NIC registration) the exporter's boot its PEER_EXPORT
named, a host arena's its READY entry's. Before a read of another process's memory is posted, each owner it reads
must be named in the grant's "boots" under the boot of the handle it is read through; else the read is refused (a
landing fails and its request computes, a move is given up), whatever order the owner's READY, its PEER_EXPORT and the
grant came in, and a READY that names another process for a location drops this rank's handles of the old one.

Whatever the switch, a READY whose arena entry names another export or NIC registration (another boot, with the switch)
drops this rank's handles of that arena, and its FABRIC mapping is closed only once the landings and moves in flight
then have ended (an attention-TP context member's landing parts too), never under a copy (it was closed at once
before, possibly under one: a copy through an unmapped import faults its reader's CUDA context). The same holds for a
lent host daemon arena's mapping (``_retire_mapping``), and for a generation rank's prefix landings as for the context
rank's landings."""

import contextlib
import os
import time
from typing import Dict, List, Optional

import numpy as np

from ...service import protocol as P

from . import transport as T
from .hostdshared import SharedArenas


#: checks (pool passes while one is retired) after which a retired import still open is logged once
_RETIRED_LONG = 100_000


class BootRefused(RuntimeError):
    """A read of another process's memory its grant does not cover (owner boots): refused before it is posted."""


class Stores:
    #: the lent host daemon arenas this rank maps (TRTLLM_ATRIUM_HOSTD_SHARED=1, hostdshared.py); None: none
    hshared = None

    def _stores_init(self) -> None:
        #: TRTLLM_ATRIUM_OWNER_BOOT=1 (opt-in, caps.SWITCHES): declare owner_boot and check every read against it
        self.owner_boot = os.environ.get("TRTLLM_ATRIUM_OWNER_BOOT", "0") == "1"
        self._stores: Dict[tuple, object] = {}
        self._store_failed: Dict[tuple, tuple] = {}
        #: ("gpu" | "vram", location) -> the boot of the process the cached handle maps (its PEER_EXPORT's)
        self._store_boot: Dict[tuple, object] = {}
        #: the same key -> that process's name (its PEER_EXPORT's: an attention-TP context member maps its peer member
        #: of the location's instance, whose name is not the location's)
        self._store_owner: Dict[tuple, str] = {}
        #: imports of replaced processes' memory: [close, landings, moves, read pressure on] in flight when retired,
        #: how many checks found it still in use (_close_retired), its key, (store, owner, boot) of the handle, and on
        #: a context member what else holds it ({"wait", "parts"}: _ctx_retired), else None
        self._retired: List[list] = []
        self.hshared = SharedArenas(self)  # (off unless TRTLLM_ATRIUM_HOSTD_SHARED=1 engages here)
        self._epoch_init()  # (the export epoch: this process's word and its owners' words, exportepoch.py)

    def _store(self, loc: int, arena: Optional[int] = None):
        """The slot store of a source/destination: own GPU pools, a peer's GPU pools, a host arena."""
        if loc in self.host_locs:
            return self._arena_store(arena)
        if loc == self.loc:
            return self.be.gpu_store()
        key = ("gpu", loc)
        s = self._stores.get(key)
        if s is None:
            self._not_at_point(key)
            m = self._ask_peer(loc)
            export = m.get("export") if m else None
            if export is None:
                raise RuntimeError(f"atrium: no export for location {loc}")
            s = self.be.peer_store(export, self.locs.get(loc, {}).get("name", str(loc)))
            self._stores[key] = s
            self._store_boot[key], self._store_owner[key] = m.get("export_boot"), m.get("name")
        return s

    def _arena_store(self, arena: int):
        """The slot store of host arena ``arena`` (a gang's: this member's arena of it), mapped on first use; a lent
        host daemon arena this rank mapped (read-only: a read's source only), its mapping's."""
        arena = arena if self.tpctx is None else self.tpctx.arena(arena)
        if self.hshared is not None and self.hshared.mapped(int(arena)):
            return self.hshared.store(int(arena))
        key = ("arena", int(arena))
        s = self._stores.get(key)
        if s is None:
            self._not_at_point(key)
            failed = self._store_failed.get(key)
            if failed is not None and time.monotonic() - failed[0] < 60.0:
                raise RuntimeError(f"arena {arena} not mappable here ({failed[1]})")
            a = self.arenas[int(arena)]
            try:
                s = self.be.arena_store(a, own=int(arena) == self.own_arena)
            except Exception as exc:  # noqa: BLE001 - remembered: no retry on every move for a minute
                self._store_failed[key] = (time.monotonic(), repr(exc))
                self.counters["arena_map_failed"] += 1
                raise
            self._stores[key] = s
        return s

    def _not_at_point(self, key: tuple) -> None:
        """A member of an attention-TP context instance maps the stores it reads at READY, on its pool thread
        (tpctx.py): at a lockstep point (the executor thread) a store it has not mapped is not made, and above all no
        PEER round trip runs there (the pool thread polls the same socket). The leader plans no landing from such a
        store, so this is a landing that cannot start (counted)."""
        if self.tpctx is not None and self.tpctx.off_pool:
            self.counters["tp_store_unmapped_at_point"] += 1
            raise RuntimeError(f"{key[0]} {key[1]} was not mapped at READY")

    def _ask_peer(self, loc: int, timeout_s: float = 30.0):
        """The directory's PEER_EXPORT of location ``loc`` (None after ``timeout_s``). Every other message received
        meanwhile waits in the backlog, in its order, for the next pump, which handles it at once (``_wait_s``): those
        before the export and those after it in the same poll (a poll returns every message queued; the ones after
        the export were dropped)."""
        self.ch.send({"t": P.PEER, "loc": int(loc), **({"member": self.lockstep.member} if self.tpctx else {})})
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            got = None
            for m in self.ch.poll(0.01):
                if got is None and m.get("t") == P.PEER_EXPORT and int(m["loc"]) == int(loc):
                    got = m
                else:
                    self._backlog.append(m)
            if got is not None:
                return got
        return None

    def _same_fabric(self, x: dict) -> bool:
        """Whether a READY entry (a location's or an arena's) is in this rank's NVLink fabric domain, so its fabric
        handles import here. An entry without a domain (the directory knows none): one domain, as before."""
        f = x.get("fabric")
        return f is None or f == self.locs.get(self.loc, {}).get("fabric")

    def _source(self, src_loc: Optional[int], arena: Optional[int], write: bool = False) -> tuple:
        """(source kind, relation to this rank) of a source or destination (transport.py): host arena ``arena``, else
        location ``src_loc``'s GPU pools, as this rank's READY describes them. A host arena's relation goes by its node
        first (its own node's host is reached over C2C whatever its domain says: a host:<node> domain of a node whose
        EGM is off), a GPU's by its domain first. A lent host daemon arena this rank mapped is a SHARED_ARENA as a
        source only: its mapping is read-only, so as a destination (``write``) it is a HOSTD_ARENA."""
        if arena is not None:
            a = self.arenas[int(arena)]
            if self.own_arena is not None and int(arena) == int(self.own_arena):
                kind = T.OWN_ARENA
            elif a.get("gang"):
                kind = T.GANG_ARENA
            elif a.get("blob"):
                kind = T.FABRIC_ARENA
            else:
                hs = self.hshared
                kind = T.SHARED_ARENA if hs is not None and not write and hs.mapped(int(arena)) else T.HOSTD_ARENA
            node = int(a["node"])
            if node == self.node:
                return kind, T.NODE_HOST
            if not self._same_fabric(a):
                return kind, T.OTHER_DOMAIN
            return kind, T.FABRIC_GEN if node in self.gen_nodes else T.FABRIC
        if int(src_loc) == self.loc:
            return T.OWN_GPU, T.SAME_GPU
        x = self.locs.get(int(src_loc), {})
        kind = T.GEN_GPU if x.get("role") == "gen" else T.CTX_GPU
        if not self._same_fabric(x):
            return kind, T.OTHER_DOMAIN
        return kind, T.NODE_GPU if x.get("node") == self.node else T.FABRIC

    def _transport(self, src_loc: Optional[int], arena: Optional[int], write: bool = False) -> str:
        """The path to a source or destination (``write``) (transport.TABLE): every transport decision of this rank
        asks it."""
        return T.transport(*self._source(src_loc, arena, write), self.cfg.gen_host_path)

    def _gpu_via_nic(self, loc: int) -> bool:
        """A GPU read over the NIC (GPUDirect RDMA): a generation GPU's, one of another NVLink fabric domain; never
        this rank's own (transport.py)."""
        return self._transport(loc, None) == T.NIC

    def _peer_vram(self, loc: int, timeout_s: float = 30.0) -> dict:
        """What a NIC read of a peer GPU's pools needs: its NIC agents' metadata and its pools' own addresses."""
        key = ("vram", int(loc))
        d = self._stores.get(key)
        if d is None:
            m = self._ask_peer(loc, timeout_s)
            nic = (m or {}).get("nic") or {}
            if not nic.get("meta") or not nic.get("pools"):
                raise RuntimeError(f"location {loc} has no NIC-registered GPU pools")
            d = {"owner": f"vram:{(m or {}).get('name', loc)}", "nic": nic["meta"], "nic2": nic.get("meta2"),
                 "vram": nic["pools"]}
            self._stores[key] = d
            self._store_boot[key], self._store_owner[key] = (m or {}).get("export_boot"), (m or {}).get("name")
        return d

    def _nic_warm(self, now: float) -> None:
        """One small read from each GPU read over the NIC (a generation GPU, a GPU of another NVLink fabric domain)
        over each rail, one GPU at a time, before its first landing: the first transfer to a new peer sets up the
        connection (a first transfer runs below link rate), and a landing should not pay for it. Two FA slots of the
        peer's pool (whatever they hold) into a scratch buffer, striped so that each rail carries one. A GPU that fails
        three times is left to its first landing."""
        self._t_warm = now + 5.0
        if self.be.nic is None or self.fa_lg is None:
            return
        if self._warm_inflight is not None:
            loc, h, t0 = self._warm_inflight
            st = self.be.nic_state(h)
            if st == "PROC":
                if now - t0 < 10.0:
                    self._t_warm = now + 0.005
                    return
                self.counters["nic_warm_timeout"] += 1  # (it writes the scratch buffer only)
            elif st == "DONE":
                self._warmed.add(loc)
                self.lat["nic_warm"].add((now - t0) * 1e3)
            else:
                self.counters["nic_warm_failed"] += 1
            self._warm_inflight = None
        todo = [lc for lc, x in sorted(self.locs.items())
                if self._gpu_via_nic(lc) and lc not in self._warmed and self._warm_tries[lc] < 3]
        if not todo:
            self._t_warm = now + 30.0  # (new generation GPUs come with a new READY)
            return
        loc = todo[0]
        self._warm_tries[loc] += 1
        try:
            d = self._peer_vram(loc, timeout_s=2.0)
            groups = (d.get("vram") or {}).get("groups")
            theirs = None if groups is None else sum(int(x[1]) for x in groups.get(str(self.fa_lg), ()))
            if theirs is not None and theirs != int(self.be.page_bytes(self.fa_lg)):
                # head slices of an attention-TP member: no whole-head read of its GPU (Location.readable)
                self._warmed.add(loc)
                self.counters["nic_warm_skipped_layout"] += 1
                self._t_warm = now + 0.005
                return
            two = np.arange(2, dtype=np.int64)
            h = self.be.nic_transfer("read", self.be.scratch_store(2), {self.fa_lg: two}, d, {self.fa_lg: two},
                                     stripe=True)
        except Exception as exc:  # noqa: BLE001 - its first landing connects instead
            self.counters["nic_warm_failed"] += 1
            self._log("warning", f"NIC warm-up of location {loc} failed: {exc!r}")
            self._t_warm = now + 1.0
            return
        self._warm_inflight = (loc, h, now)
        self._t_warm = now + 0.005

    def _needs_nic(self, src_loc: int, arena: Optional[int]) -> bool:
        """A source (location, arena or None) of a copy plan read over the NIC (transport.py)."""
        return self._transport(src_loc, arena) == T.NIC

    def _via_nic(self, arena: Optional[int], write: bool = False) -> bool:
        """Whether this rank reads (``write``: writes) host arena ``arena`` over the NIC (transport.py): a host
        daemon's arena on any node, this rank's own included (no fabric export; the peer is the daemon's NIC agent,
        never this process's own), but a read of one it lends and this rank mapped; an arena of a generation node
        other than its own, by ``gen_host_path`` (its fabric path crosses that node's GPUs); or one of another NVLink
        fabric domain."""
        return arena is not None and self._transport(None, arena, write) == T.NIC

    def _path(self, src_loc: int, arena: Optional[int] = None, write: bool = False) -> str:
        """The name of the path a source is read by (a destination written by, ``write``) (transport.label): the
        counters' load_bytes_<name> and move_bytes_<name>; one that starts with "nic" goes over the NIC. A host
        location named without its arena (a pull's counter): by its node alone."""
        if arena is None and src_loc in self.host_locs:
            node = self.host_locs[src_loc]
            return "host_node" if node == self.node else "host_gen_fabric" if node in self.gen_nodes else "host_remote"
        kind, rel = self._source(src_loc, arena, write)
        role = self.locs.get(int(src_loc), {}).get("role", "?") if arena is None else "?"
        return T.label(kind, rel, T.transport(kind, rel, self.cfg.gen_host_path), role)

    def _copy_into(self, dst_store, plan: dict, nic: Optional[list] = None, stream=None,
                   stores: Optional[dict] = None) -> int:
        """plan: {(src loc, arena or None): {lg: ([dst slots], [src slots])}} -> copies queued (copy engines; on
        ``stream``, the backend's own when None), NIC reads started (handles appended to ``nic``); returns bytes.
        ``stores``: the store a source's copies read, where it is not this rank's current one (``_bound_stores``)."""
        nbytes = 0
        for (src_loc, arena), groups in plan.items():
            dst = {lg: np.concatenate(d) for lg, (d, s) in groups.items()}
            src = {lg: np.concatenate(s) for lg, (d, s) in groups.items()}
            bound = stores.get((src_loc, arena)) if stores else None
            path = self._transport(src_loc, arena)
            if path == T.NIC:
                peer = self.arenas[int(arena)] if arena is not None else self._peer_vram(src_loc)
                nic.append(self.be.nic_transfer("read", dst_store, dst, peer, src))
            elif path == T.REFUSE:
                raise RuntimeError(f"no path to {'arena' if arena is not None else 'location'} "
                                   f"{arena if arena is not None else src_loc} from here")
            elif stream is not None:  # (LOCAL: its own pools, the store of its own location; CE: a mapping)
                self.be.copy(dst_store, dst, self._store(src_loc, arena) if bound is None else bound, src,
                             stream=stream)
            else:
                self.be.copy(dst_store, dst, self._store(src_loc, arena) if bound is None else bound, src)
            for lg, d in dst.items():
                nbytes += int(d.size) * self.be.page_bytes(lg)
        return nbytes

    def _nic_poll(self, handles: list) -> tuple:
        """(handles still in flight, failures among the others)."""
        pending, failed = [], 0
        for h in handles:
            st = self.be.nic_state(h)
            if st == "ERR":
                failed += 1
            elif st != "DONE":
                pending.append(h)
        return pending, failed

    def _nic_drain(self, handles: list, timeout_s: float = 60.0, left: Optional[list] = None) -> int:
        """Wait for NIC transfers to end (a failed landing's or move's pages are reused only after); failures.
        ``left``: gets the transfers still running after ``timeout_s`` (their destination is kept: exportepoch.py)."""
        failed = 0
        t0 = time.monotonic()
        while handles and time.monotonic() - t0 < timeout_s:
            handles, f = self._nic_poll(handles)
            failed += f
            if handles:
                time.sleep(0.001)
        if handles:
            self.counters["nic_drain_timeout"] += 1
            self._log("error", f"{len(handles)} NIC transfers still running after {timeout_s} s")
            if left is not None:
                left.extend(handles)
        return failed + len(handles)

    # ------------------------------------------------------------------------------ owner boots
    def _read_owners(self, src_loc: int, arena: Optional[int]) -> list:
        """[(owner name, boot of the handle this rank reads it through)] of one source of a copy plan (location,
        arena or None): a host arena's owner (a gang's: each member arena's), a peer GPU's (the process its PEER_EXPORT
        named: an attention-TP context member's, its peer member; a readable instance's: each member's); none for this
        process's own memory. A peer GPU's handle is made here when this rank has none yet, as its first read would."""
        if arena is not None:
            a = self.arenas[int(arena)]
            ids = [int(x) for x in a["gang"]] if a.get("gang") else [int(arena)]
            return [(self.arenas[i].get("owner"), self.arenas[i].get("boot")) for i in ids if i != self.own_arena]
        if int(src_loc) == self.loc:
            return []
        if self.gang.is_vram(src_loc, None):
            return [(m.get("name"), m.get("boot")) for m in self.gang.vram[int(src_loc)]["members"]]
        key = ("vram" if self._gpu_via_nic(src_loc) else "gpu", int(src_loc))
        if key not in self._stores:
            (self._peer_vram if key[0] == "vram" else self._store)(int(src_loc))
        return [self._handle_label(key)]

    def _handle_label(self, key: tuple) -> tuple:
        """(owner name, boot) of the process the handle ``key`` maps: a peer GPU's as its PEER_EXPORT named them, a
        host arena's as the READY it was mapped under does."""
        if key[0] == "arena":
            a = self.arenas.get(int(key[1])) or {}
            return a.get("owner"), a.get("boot")
        return self._store_owner.get(key) or self.locs.get(int(key[1]), {}).get("name"), self._store_boot.get(key)

    @staticmethod
    def _granted(label: tuple, boots: Optional[dict]) -> bool:
        """Whether a grant's ``boots`` name the owner of a handle labelled ``label`` (owner, boot) under its boot."""
        return boots is not None and label[0] in boots and boots[label[0]] == label[1]

    def _bound_stores(self, plan: dict, boots: Optional[dict], token: tuple) -> Optional[dict]:
        """Owner boots, a context member at the lockstep point that starts a landing, whose grant the leader checked
        against this member's reported handles (tpctx.py): each source of ``plan`` is read through the handle that maps
        the boot the grant ``boots`` names for its owner. That is the current handle, or, when a READY replaced the
        owner after the report, the retired import of the granted process, still open (``_ctx_retired``): a FABRIC
        import holds the physical allocation, so it reads the bytes the grant covers, and the landing (``token``: its
        part's ref and plan id) holds it open until its copies end. Returns {(location, arena): retired store}; None
        when a source has no handle of the granted boot any more: the member fails its landing alone (counted
        tp_point_boot_unbound)."""
        out = {}
        for src_loc, arena in plan:
            key = ("arena", self.tpctx.arena(arena)) if arena is not None else ("gpu", int(src_loc))
            if src_loc == self.loc or key == ("arena", self.own_arena):
                continue  # (this process's own memory)
            if key in self._stores and self._granted(self._handle_label(key), boots):
                continue
            ent = next((e for e in self._retired if e[5] == key and e[7] is not None and e[6][0] is not None
                        and self._granted(e[6][1:], boots)), None)
            if ent is None:
                self.counters["tp_point_boot_unbound"] += 1
                if self.counters["tp_point_boot_unbound"] <= 20:
                    now = self._handle_label(key) if key in self._stores else "no handle"
                    self._log("warning", f"no handle of {key[0]} {key[1]} maps the boot its grant names ({now}): "
                                         f"the landing fails on this member")
                return None
            ent[7]["parts"].add(token)
            out[(src_loc, arena)] = ent[6][0]
            self.counters["tp_point_bound_retired"] += 1
        return out

    @staticmethod
    def _grant_boots(grants) -> Optional[dict]:
        """The "boots" of several grants (a plan's loads) as one {owner name: boot}; None when two of them name one
        owner under different boots (no handle serves both)."""
        out: dict = {}
        for g in grants:
            for owner, boot in (g.get("boots") or {}).items():
                if out.setdefault(owner, boot) != boot:
                    return None
        return out

    def _boot_refused(self, keys, boots: Optional[dict]) -> Optional[str]:
        """Why a read of the sources ``keys`` ((location, arena or None) of a copy plan) is not granted under
        ``boots`` (the grant's; None: two boots for one owner), or None when it is: every owner whose memory it reads
        is named there, under the boot of the handle it is read through. Counted (read_refused_boot). None without
        the switch (the rank does not declare owner_boot: its grants carry no boots)."""
        if not self.owner_boot:
            return None
        why = "two boots for one owner" if boots is None else None
        owners = () if why else (o for src_loc, arena in keys for o in self._read_owners(src_loc, arena))
        for owner, have in owners:
            if owner not in boots:
                why = f"{owner} is not granted"
            elif boots[owner] != have:
                why = f"{owner} is granted under boot {boots[owner]}, its handle maps boot {have}"
            if why:
                break
        if why:
            self.counters["read_refused_boot"] += 1
            if self.counters["read_refused_boot"] <= 20:
                self._log("warning", f"a read is not granted: {why}")
        return why

    def _write_targets(self, mv: dict) -> dict:
        """{arena index: (export, NIC registration, boot)} of the other processes' host arenas move ``mv`` writes (a
        GPU -> host move, a host write), as this rank's READY names them now."""
        if mv.get("op") not in (None, "write"):
            return {}
        arena = P.split_global_slot(P.unpack(mv["dst_slots"]))[0]
        if self.lockstep is not None:
            arena = self.lockstep.map_arena(arena)  # (gang slots: this member's own arena)
        own = -1 if self.own_arena is None else int(self.own_arena)
        return {a: tuple(self.arenas.get(a, {}).get(k) for k in ("blob", "nic", "boot"))
                for a in np.unique(arena).tolist() if a != own}

    def _write_replaced(self, mv: dict) -> Optional[str]:
        """A move part a member posts later than it arrived (at its lockstep point): why it must not be posted now,
        or None. Its targets were recorded on arrival (TRTLLM_ATRIUM_OWNER_BOOT=1: lockstep.intercept); a READY since
        that names another export, NIC registration or boot for one of them gave that arena to another process, whose
        allocator may have handed the part's slots out again. Counted (write_refused_replaced)."""
        then, now = mv.get("_targets"), self._write_targets(mv)
        changed = sorted(a for a, ident in (then or {}).items() if now.get(a) != ident)
        if not changed:
            return None
        self.counters["write_refused_replaced"] += 1
        return f"arena {changed[0]} is another process's since the part arrived"

    def _retire_replaced(self, locs: dict, arenas: dict) -> None:
        """READY (``locs``, ``arenas``: its entries by id): a location or an arena whose owner is another process now
        (another boot, named with the switch alone; an arena also: another export or NIC registration) loses what this
        rank imported or connected of the old one. Its cached handles go now; an import is closed once the landings
        and moves in flight now have ended (``_close_retired``). Where each exporting owner's export epoch word is
        comes with them (``_epoch_ready``); the lent host daemon arenas of this node are mapped, or their mappings
        retired, by ``hshared`` (hostdshared.py)."""
        self._epoch_ready(locs, arenas)
        if self.hshared is not None:
            self.hshared.on_ready(arenas)
        for lc, x in locs.items():
            old = self.locs.get(lc)
            if old is not None and old.get("boot") != x.get("boot"):
                self._retire(("gpu", lc), old.get("name", str(lc)))
                self._retire(("vram", lc))
                self._warmed.discard(lc)
        for idx, a in arenas.items():
            old = self.arenas.get(idx)
            if old is not None and any(old.get(k) != a.get(k) for k in ("blob", "nic", "boot")):
                self._store_failed.pop(("arena", idx), None)
                self._retire(("arena", idx), idx)
                self.counters["arena_replaced"] += 1
        if self._retired:
            self._close_retired()

    def _retire(self, key: tuple, imported=None) -> None:
        label = self._handle_label(key)
        store = self._stores.pop(key, None)
        self._store_boot.pop(key, None)
        self._store_owner.pop(key, None)
        close = None if imported is None else self.be.forget_import((key[0], imported))
        if close is not None:
            self._retire_mapping(key, store, label, close)

    def _retire_mapping(self, key: tuple, store, label: tuple, close) -> None:
        """A handle of a replaced process's memory (an import, or a lent arena's mapping: hostdshared.py) stops being
        read through; ``close`` runs once the landings (a generation rank's prefix landings too) and moves in flight
        now have ended (``_close_retired``). ``label``: (owner, boot) of the process it maps."""
        # (a context member: its landing parts in flight may read through it, and with owner boots the leader may have
        # decided a landing on its report of this handle)
        ctx = None
        if self.tpctx is not None:
            ctx = {"wait": self.owner_boot, "parts": self.tpctx.part_keys()}
        self._retired.append([close, self._landings_in_flight(), {e[0] for e in self._moves},
                              self._pressure is not None, 0, key, (store,) + tuple(label), ctx])
        self.counters["imports_retired"] += 1

    def _landings_in_flight(self) -> set:
        """The landings that may read through a handle now: a context rank's, and a generation rank's prefix
        landings (genlanding.py)."""
        return {id(st) for st in self._landing} | {id(rec) for rec in self._gl_live}

    def _close_retired(self) -> None:
        """Closes each retired import none of whose landings and moves is still in flight (a failed landing whose
        transfers still run keeps every one open, as does the read-pressure test that was running), and on a context
        member none ``_ctx_retired`` holds (decided under the hold lock, which a lockstep point and an activation that
        start a landing hold: its part is in flight once they release it). Called on each pass only while one is
        retired.
        Visible while one stays open: the counter imports_retired_open (how many, in the stats line), and one warning
        per import still open after ``_RETIRED_LONG`` checks (no clock read)."""
        ctx = self.tpctx is not None
        with self._hold_lock if ctx else contextlib.nullcontext():
            users = self.tpctx.retired_users() if ctx else None
            lands, moves = self._landings_in_flight(), {e[0] for e in self._moves}
            keep = []
            for ent in self._retired:
                if (ent[1] & lands or ent[2] & moves or self._hung_landings or (ent[3] and self._pressure is not None)
                        or self._ctx_retired(ent, users)):
                    ent[4] += 1
                    if ent[4] == _RETIRED_LONG:
                        self.counters["imports_retired_open_long"] += 1
                        self._log("warning", f"the import {ent[5]} of a replaced process is still open after {ent[4]} "
                                             f"checks: a landing or move of its time, a failed landing's transfers, "
                                             f"or a landing the leader may still decide on it, holds it")
                    keep.append(ent)
                    continue
                ent[0]()
                self.counters["imports_closed"] += 1
            self._retired = keep
            self.counters["imports_retired_open"] = len(keep)

    @staticmethod
    def _ctx_retired(ent: list, users: Optional[tuple]) -> bool:
        """Whether a context member's retired import is still held: while a landing part that may read it (in flight
        at its retirement, or with owner boots bound to it at a point: ``parts``) still copies; with owner boots also
        while the leader may decide a landing on the report that named it (``wait``, until the leader's word that it
        has a later report of this member: tpctx ``maps_seen``) and while a verdict kept for a request not active yet
        is granted under its boot. ``users``: (the parts in flight, the (owner, boot) pairs the kept verdicts' grants
        name), tpctx ``retired_users``."""
        ctx = ent[7]
        return (ctx is not None and users is not None
                and bool(ctx["wait"] or ctx["parts"] & users[0] or tuple(ent[6][1:]) in users[1]))
