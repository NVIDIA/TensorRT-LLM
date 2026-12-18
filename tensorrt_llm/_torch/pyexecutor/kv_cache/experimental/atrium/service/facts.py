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
"""Engine facts: what a participant declares about its engine or its node in its hello (``capabilities``: the
protocol's CAP_* names; ``kv_bufs``), and what the service does with them.

A fact a hello does not declare takes its default, which is the behaviour of a participant that declares none of them
(a TensorRT-LLM rank): then nothing here changes a message.

A mixin of ``AtriumService`` (service.py): its methods read and change the service's state."""

from typing import Optional

import numpy as np

from . import protocol as P
from .instance import head_slices
from .records import _core


#: what each core switch made for another engine (core/config.py ENGINE_SWITCHES, whose text says it in words) needs of
#: the deployment, checked when the directory is built: a switch that is on but whose needs do not hold stays idle (it
#: is turned off, and the build says why), as an adapter's switch does where its capabilities do not hold.
#: Each need: ("fact", role, CAP_*): a participant of that role declares the fact; ("policy" | "path", field,
#: value): a setting has that value. () : nothing beyond its own setting (a layout's choice of targets)
ENGINE_NEEDS = {
    "ctx_private_host": (("fact", "ctx", P.CAP_PRIVATE_COPIES),),
    "ctx_finish_spill": (("fact", "ctx", P.CAP_PRIVATE_COPIES),),
    "ctx_spill_retry": (("fact", "ctx", P.CAP_PRIVATE_COPIES),),
    "gen_reads_rest_only": (("fact", "gen", P.CAP_RETRACTS),),
    "lost_main_handover": (("fact", "gen", P.CAP_RETRACTS),),
    "load_moving_source": (("path", "gen_read_via_nic", True),),
    "move_leased": (("fact", "ctx", P.CAP_PLAN_REPLACE),),
    "evict_hint": (("policy", "kind", "lru"),),
    "evict_global": (),
    "flip_at_finish": (("policy", "copies", True), ("policy", "gen_finish", "stay")),
    "flip_anywhere": (("policy", "copies", True),),
    "flip_leased": (("policy", "copies", True),),
    "gen_demote_targets": (),
    "ctx_private_copies": (("fact", "ctx", P.CAP_PRIVATE_COPIES),),
    "ctx_resident": (("fact", "ctx", P.CAP_PRIVATE_COPIES),),
}


class Refusal(ValueError):
    """What participants declare does not fit together, which no single hello shows: the build refuses the deployment
    (every participant is told REFUSED, with the reason, and the directory is not built)."""


class EngineFacts:
    """The service's decisions on what participants declare."""

    def _refuse(self, p) -> Optional[str]:
        """Why participant p cannot join this pool (None: it can). Its fingerprint differs from a whole-head worker's
        (an attention-TP member holds head slices, checked against the whole block when the directory is built; a host
        daemon has no KV layout), or its KV buffers do not fit the others' (``kv_bufs``, compared by key: a key's bytes
        per page differ, a buffer of a ctx is missing on a gen, which the ctx reads its loads from, or two members of
        one group hold the same buffer), or a ctx declares private_copies otherwise than the ctx ranks known."""
        if (p.role != P.HOSTD and not p.declares(P.CAP_HOST_MIRROR)
                and any(ar.owner.role == P.HOSTD and ar.mirror for ar in self.arenas)):
            return f"{P.CAP_HOST_MIRROR}: {p.name} must honour the already mirrored host daemon arenas"
        if self.parts and not p.instance and p.role != P.HOSTD:
            ref = next((q for q in self.parts.values() if not q.instance and q.role != P.HOSTD), None)
            if ref is not None and p.fingerprint != ref.fingerprint:
                return f"KV layout {p.fingerprint} differs from {ref.name}'s {ref.fingerprint}"
        if p.role == "ctx":
            # the directory keeps the ctx GPUs' copies one way (the core's ctx_private_copies, the ctx role's demotion
            # targets): every ctx declares private_copies alike, or a plan would pick moves the service must refuse
            ref = next((q for q in self.parts.values() if q.role == "ctx" and q.name != p.name), None)
            if ref is not None and self._private_ctx(p) != self._private_ctx(ref):
                return (f"{P.CAP_PRIVATE_COPIES}: {p.name} declares {self._private_ctx(p)}, {ref.name} "
                        f"{self._private_ctx(ref)}; every ctx of a deployment declares it alike")
        why = self._refuse_facts(p)
        if why or not p.kv_bufs:
            return why or self._refuse_whole_block(p)
        for q in self.parts.values():
            if q.name == p.name or not q.kv_bufs:
                continue
            for key in sorted(p.kv_bufs.keys() & q.kv_bufs.keys()):
                if p.kv_bufs[key] != q.kv_bufs[key]:
                    return f"KV buffer {key}: {p.kv_bufs[key]} bytes per page, {q.kv_bufs[key]} at {q.name}"
            same = p.instance and q.instance and p.instance.get("name") == q.instance.get("name")
            if same and p.kv_bufs.keys() & q.kv_bufs.keys():
                return (f"KV buffers {sorted(p.kv_bufs.keys() & q.kv_bufs.keys())[:3]} are also held by {q.name}, "
                        f"another member of group {p.instance['name']} (each holds its own part of a block)")
            if {p.role, q.role} == {"ctx", "gen"}:
                ctx, gen = (p, q) if p.role == "ctx" else (q, p)
                missing = sorted(ctx.kv_bufs.keys() - gen.kv_bufs.keys())
                if missing:
                    return f"KV buffers {missing[:3]} of ctx {ctx.name} are not on gen {gen.name}"
        return self._refuse_whole_block(p)

    def _refuse_whole_block(self, p) -> Optional[str]:
        """A ctx group's whole block (its members' ``kv_logical``) is a whole-head worker's page (its groups' page
        bytes): a member and a worker that disagree are refused at the hello, not only when the directory is built
        (a decode rank with KV buffers the stages do not hold, a draft pool on decode only, say). Gen instances keep
        their check at the build."""

        def block(q):
            if q.instance and q.role == "ctx":
                return dict(q.kv_logical), True
            if not q.instance and q.role != P.HOSTD and q.groups:
                return {int(g["lg"]): int(g["page_bytes"]) for g in q.groups}, False
            return {}, False

        mine, member = block(p)
        if not mine:
            return None
        for q in self.parts.values():
            theirs, other = block(q)
            if q.name != p.name and theirs and member != other and theirs != mine:
                group, worker = (p, q) if member else (q, p)
                return (f"ctx group {group.instance['name']}'s whole block {group.kv_logical} (bytes per page by layer "
                        f"group) is not {worker.name}'s page {block(worker)[0]}: a worker holds KV buffers the "
                        f"group's members do not, or the other way round")
        return None

    def _refuse_facts(self, p) -> Optional[str]:
        """Why participant p's declared facts do not fit (None: they do), as far as its own hello and the participants
        known show it: a ctx group's member says how it splits a block (CAP_SLICES, the same as the group's members
        known) and carries no host arena (its part of a block is no whole block); an arena by KV buffer needs no window
        layer group; a long queue declares how long a request may wait (seconds)."""
        if p.instance and p.role == "ctx":
            name, split = p.instance.get("name"), p.declares(P.CAP_SLICES)
            if split not in P.CTX_GROUP_SLICES:
                return (f"ctx group {name}: {p.name} declares {P.CAP_SLICES} {split!r}; every member of a ctx group "
                        f"declares one of {list(P.CTX_GROUP_SLICES)}")
            other = next((q for q in self.parts.values() if q.instance and q.name != p.name and q.role == "ctx"
                          and q.instance.get("name") == name and q.declares(P.CAP_SLICES) != split), None)
            if other is not None:
                return (f"ctx group {name}: {p.name} declares {P.CAP_SLICES} {split!r}, {other.name} "
                        f"{other.declares(P.CAP_SLICES)!r}: its members declare the same")
            if p.arena and split != P.SLICES_HEADS:  # (a heads group's arenas are its host domain, a gang)
                return f"ctx group {name}: {p.name} has a host arena (its part of each block): not served"
        if p.declares(P.CAP_ARENA_REGIONS) and any(g.get("window") is not None for g in p.groups):
            return f"{P.CAP_ARENA_REGIONS} with a window layer group: not served (one full-attention layer group)"
        q = p.declares(P.CAP_LONG_QUEUES)
        if q is not None and q is not False and (isinstance(q, bool) or not isinstance(q, (int, float)) or q <= 0):
            return f"{P.CAP_LONG_QUEUES} {q!r}: the longest a request may wait in its engine's queue, in seconds (> 0)"
        s = p.declares(P.CAP_HOSTD_SHARED)
        if s is not None and (p.role != P.HOSTD or not isinstance(s, str) or not s):
            return f"{P.CAP_HOSTD_SHARED} {s!r}: the socket a host daemon lends its arena on (a name)"
        return None

    def _refuse_deployment(self, why, out) -> None:
        """A Refusal at the build: every participant is told REFUSED (they do not join, and say no hello again), the
        directory is not built, and every later hello is refused with the same reason."""
        self.refused_deployment = why
        self.counters["deployment_refused"] += 1
        print(f"[atrium-svc] REFUSED the deployment: {why}: the directory is not built", flush=True)
        for q in self.parts.values():
            out.append((q.name, {"t": P.REFUSED, "why": why}))

    def _refused(self, name, p, why, out) -> None:
        self.counters["hello_refused_layout"] += 1
        if self.counters["hello_refused_layout"] <= 64:
            print(f"[atrium-svc] REFUSED {name} (host {p.host}): {why}: it does not join this pool", flush=True)
        out.append((name, {"t": P.REFUSED, "why": why}))

    # ------------------------------------------------------------------ private copies, own arenas
    @staticmethod
    def _private_ctx(p) -> bool:
        """A ctx whose GPU's copies are its engine's own (CAP_PRIVATE_COPIES)."""
        return p.role == "ctx" and bool(p.declares(P.CAP_PRIVATE_COPIES))

    def _unread(self) -> tuple:
        """What a lookup does not read: gen GPUs without the gen pool, the instances' locations and host domains that
        no reader gathers, ctx GPUs whose copies are private (their engines' own) and ctx groups."""
        return (() if self.gen_pool else ("gen",)) + self._sealed + self._ctx_unread

    @staticmethod
    def _nodes(parts, node_of) -> dict:
        """{participant: node}: its host's (node_of), except where a rank writes only its own arena, one arena per move
        (CAP_OWN_ARENA): such a rank is, with its arena, a node of its own (its "host_same_node" demotion target is its
        arena, the only one it writes: one host location per machine would count the other ranks' arenas as room it
        can use), and so is each host daemon's arena (a host location is room for one move of such a writer: several
        daemons of one machine as one location would count room no single move can take)."""
        own = {p for p in parts if p.arena and p.role != P.HOSTD and p.declares(P.CAP_OWN_ARENA)}
        if not own:
            return {p: node_of[p.host] for p in parts}
        # (the others keep their host's node, an instance's host domain included: hosts node_of merged stay one node)
        key = {p: (node_of[p.host], p.device if p in own else -2 - int(p.numa or 0) if p.role == P.HOSTD else -1)
               for p in parts}
        ids = {k: i for i, k in enumerate(sorted(set(key.values())))}
        return {p: ids[k] for p, k in key.items()}

    @staticmethod
    def _machines(parts, node_of) -> dict:
        """{participant: machine} where _nodes split a machine into several nodes (a rank writes only its own arena):
        a host daemon and a rank that writes any arena are on their machine (node_of's node), whose host locations
        are their "host_same_node" targets whatever the split; a rank that writes only its own arena keeps its own
        node as its machine (its own arena is the one host location it writes). {} without the split (every machine
        is a node)."""
        if not any(p.arena and p.role != P.HOSTD and p.declares(P.CAP_OWN_ARENA) for p in parts):
            return {}
        return {p: ("machine", node_of[p.host]) for p in parts
                if not (p.arena and p.role != P.HOSTD and p.declares(P.CAP_OWN_ARENA))}

    def _fact_policy(self, pol, gpus) -> None:
        """What the declared facts say of the core's policy, the one source of each (applied after --set, which may not
        name them: service.FACT_SETS). The ctx ranks' copies are private (every ctx declares it alike, _refuse): the
        core's ctx_private_copies is on, the ctx GPUs have no demotion targets (nobody moves bytes out of one: what
        rests there is dropped when room is needed) and hold no secondary copy the directory makes ("ctx" out of
        copies_at). Private head-sliced members additionally enable the independent host export policies."""
        cc = _core()[0]
        ctxs = [p for p in gpus if p.role == "ctx"]
        if ctxs and all(self._private_ctx(p) for p in ctxs):
            pol.ctx_private_copies = True
            pol.demote_targets[cc.CTX] = ()
            if all(head_slices(p) for p in ctxs):
                pol.ctx_private_host = pol.ctx_finish_spill = pol.ctx_spill_retry = True
            pol.copies_at = tuple(x for x in pol.copies_at if x != cc.CTX)

    def _facts_table(self, parts) -> None:
        """One line per engine fact some participant declares, printed once at build: who, and what it changes."""
        rows = [(P.CAP_PRIVATE_COPIES, [p.name for p in parts if self._private_ctx(p)],
                 "lookups do not read their GPUs; their occupancy is their FREE report; the core's ctx_private_copies "
                 "on; the ctx GPUs have no demotion targets (nothing moves out of them)"),
                (P.CAP_OWN_ARENA, [p.name for p in parts if p.arena and p.declares(P.CAP_OWN_ARENA)],
                 "each with its arena a node of its own; a move out of its GPU into one arena, its own or a host "
                 "daemon's; no host -> host moves"),
                (P.CAP_ARENA_REGIONS, [p.name for p in parts if p.declares(P.CAP_ARENA_REGIONS)],
                 f"host daemons' arenas carved by KV buffer {list(self._carve_bufs or ())}"),
                (P.CAP_HOST_MIRROR, [p.name for p in parts if p.declares(P.CAP_HOST_MIRROR)],
                 "mirrored host daemon buffers only when every engine rank honours the mapping"),
                (P.CAP_NO_GPUS, [p.name for p in parts if p.role == P.HOSTD and p.declares(P.CAP_NO_GPUS)],
                 "nodes without a role (host_nogpu demotion targets)"),
                (P.CAP_HOSTD_SHARED, [p.name for p in parts if self._hs_socket(p)],
                 "their arenas lent to the GPU ranks of their node that map them (read over C2C there; NIC writes)"),
                (P.CAP_MAPS_HOSTD_SHARED, [p.name for p in parts if self._hs_reader(p)],
                 "they map the lent arenas of their node's host daemons; the core prices those reads as C2C")]
        for cap, names, what in rows:
            if names:
                print(f"[atrium-svc] engine fact | {cap} | {', '.join(names)} | {what}", flush=True)
        ctxs = [p for p in parts if p.role == "ctx"]
        if ctxs and all(self._private_ctx(p) and head_slices(p) for p in ctxs):
            print("[atrium-svc] private_copies with slices=heads | FA and window exports spill to their host domain "
                  "with bounded retries", flush=True)

    def _alloc_own(self, ars, lg, n, prefer):
        """n slots for a move out of the GPU of ``prefer`` (CAP_OWN_ARENA): in one arena it writes, its own or a host
        daemon's (the most free first); None if none has them (no spread over several arenas)."""
        for a in sorted((a for a in ars if a.owner is prefer or a.owner.role == P.HOSTD), key=lambda a: -a.alloc[lg].free):
            s = a.alloc[lg].alloc(n)
            if s is not None:
                return P.global_slot(a.idx, s)
        return None

    # ------------------------------------------------------------------ plans that read lost bytes, long queues
    def _void_readers(self, p, out, lost=None, arenas=()) -> int:
        """Plans answered already that read rank p's GPU pages (``lost``: only these slots; None: all of them) or
        slots of ``arenas`` (a new process starts them afresh), found before the drop cuts their leases: each one's
        ctx that declares CAP_PLAN_VOID is told its plan is void (PLAN void: its request computes, unless its engine
        has started the read). Counter plans_voided; returns how many."""
        if not any(q.declares(P.CAP_PLAN_VOID) for q in self.parts.values()):
            return 0
        st = self.core.ls[p.loc] if p.loc is not None else None
        n = 0
        for r in (*self.reqs.values(), *self.orphans.values()):
            ls = r.lease
            if (ls is None or ls.released or r.deferred is not None or r.ctx.lost
                    or not r.ctx.declares(P.CAP_PLAN_VOID)):
                continue
            if any(self._reads_lost(run, a, b, s0, st, lost, arenas) for run, a, b, s0 in ls.ranges):
                n += 1
                out.append((r.ctx.name, {"t": P.PLAN, "req": r.ref, "q": 0, "loads": [], "void": True}))
        self.counters["plans_voided"] += n
        return n

    def _reads_lost(self, run, a, b, s0, st, lost, arenas) -> bool:
        """A lease's range [a, b) of ``run`` at ``s0`` reads what is lost: rank p's GPU (``st``; ``lost``: only those
        slots) or slots of ``arenas``."""
        if st is not None and s0 is st:
            return lost is None or any(
                c.loc is st and c.slots is not None and c.a < b and c.b > a
                and any(int(v) in lost for v in np.asarray(c.slots)[max(a, c.a) - c.a:min(b, c.b) - c.a])
                for c in run.ext)
        return bool(arenas) and s0.loc.kind == "host" and self._in_arenas(self._copy_slots(run, a, b, s0), arenas)

    def _renew_queued(self, now) -> None:
        """CAP_LONG_QUEUES: the lease of every plan answered to such a ctx is renewed while its request waits in the
        engine's queue: until LANDED, CTX_FREE or the rank's loss, and at most the time the ctx declares (seconds,
        counted from the first renewal); then the lease time-out runs as for any lease, so a request the engine dropped
        without a word does not pin its sources for the process's life. The lease time-out is for leases nobody will
        end, and a source given up under a waiting plan is read after its pages went to another request."""
        for r in (*self.reqs.values(), *self.orphans.values()):
            ls = r.lease
            if ls is None or ls.released or r.finished or r.ctx.lost or not r.ctx.declares(P.CAP_LONG_QUEUES):
                continue
            if r.renew_until is None:
                r.renew_until = now + float(r.ctx.declares(P.CAP_LONG_QUEUES))
            if now < r.renew_until:
                ls.t = now
            else:
                self.counters["queued_lease_renewal_ended"] += r.renew_until > 0
                r.renew_until = 0.0

    # ------------------------------------------------------------------ host arenas by KV buffer, nodes without GPUs
    def _buffer_carve(self, gpus) -> Optional[dict]:
        """CAP_ARENA_REGIONS: the KV buffers ({key: bytes per page}, in order) a host daemon's arena is carved by: those
        of a participant that declares it and holds whole blocks (they add up to the page bytes). None when none
        declares it: the arena is carved whole-head (_carve)."""
        decl = [p for p in gpus if p.declares(P.CAP_ARENA_REGIONS)]
        if not decl:
            return None
        whole = next((p for p in decl if sum(p.kv_bufs.values()) == self.page_bytes[self.fa_lg]), None)
        if whole is None:
            raise Refusal(f"{P.CAP_ARENA_REGIONS}: {', '.join(p.name for p in decl)} declare it, but none holds whole "
                          "blocks (kv_bufs adding up to the page bytes) to carve a host daemon's arena by")
        return dict(whole.kv_bufs)

    def _regions(self, ar) -> Optional[dict]:
        """A host daemon's arena carved by KV buffer: {key: [address, bytes per page, slots]}, one region after another
        from its base; None when it is carved whole-head."""
        if not self._carve_bufs or ar.chunks is not None:
            return None
        ar.mirror = all(p.declares(P.CAP_HOST_MIRROR) for p in self.parts.values() if p.role != P.HOSTD)
        n, at, out = int(ar.num_slots.get(self.fa_lg, 0)), int(ar.base), {}
        for key, b in self._carve_bufs.items():
            out[key] = [at, int(b), n]
            at += n * int(b)
        return out

    @staticmethod
    def _worker_regions(p) -> Optional[dict]:
        """The regions of a rank's own arena addressed by KV buffer (its hello's), relayed to its readers."""
        if not (p.arena and p.declares(P.CAP_ARENA_REGIONS) and p.arena.get("regions")):
            return None
        return {str(k): [int(x) for x in v] for k, v in p.arena["regions"].items()}

    def _node_roles(self, gpu_nodes) -> dict:
        """{node: role} of the host daemons' nodes without a GPU location, from the GPU workers of the daemon's
        machine: ctx when every one is a ctx worker (a daemon whose arena is a location of its own beside ctx GPUs: a
        host_ctx target), gen when any is a gen worker (whatever their order: a machine that decodes is a generation
        machine, its host the local tier of its gens). Without any, a generation node (its GPUs run without atrium),
        unless every daemon there declares CAP_NO_GPUS: then no role, so it is a host_nogpu target."""
        cc = _core()[0]
        daemons = [p for p in self.parts.values() if p.role == P.HOSTD]
        bare = {p.node for p in daemons if p.declares(P.CAP_NO_GPUS)} - {p.node for p in daemons
                                                                         if not p.declares(P.CAP_NO_GPUS)}
        machine = {}
        for p in self.parts.values():
            if p.role != P.HOSTD:
                machine[p.host] = cc.GEN if p.role == "gen" or machine.get(p.host) == cc.GEN else cc.CTX
        out = {}
        for p in daemons:
            n = p.node
            if n in self.hostd_nodes and n not in gpu_nodes and (p.host in machine or n not in bare):
                out.setdefault(n, machine.get(p.host, cc.GEN))
        return out

    # ------------------------------------------------------------------ host daemons' arenas lent to their node's GPUs
    @staticmethod
    def _hs_socket(p) -> Optional[str]:
        """The socket host daemon p lends its arena on (CAP_HOSTD_SHARED); None for anyone else, an empty daemon too."""
        s = p.declares(P.CAP_HOSTD_SHARED)
        return s if p.role == P.HOSTD and p.arena and isinstance(s, str) and s else None

    @staticmethod
    def _hs_reader(p) -> bool:
        """A GPU rank that maps its node's lent host daemon arenas (CAP_MAPS_HOSTD_SHARED)."""
        return p.role != P.HOSTD and bool(p.declares(P.CAP_MAPS_HOSTD_SHARED))

    def _hs_host(self, node) -> bool:
        """A host location every arena of which a host daemon lends to its node's GPUs (core Location.shared: their
        reads of it are C2C for a GPU that maps them). Decided at the build, from the hellos."""
        ars = self.arenas_of_node.get(node, ())
        return bool(ars) and all(self._hs_socket(ar.owner) for ar in ars)

    def _hs_meta(self, reader, ar) -> dict:
        """READY's entry of arena ``ar`` for ``reader``: {"shared": {"socket", "boot"}} where the reader maps lent arenas
        and the arena is one its node's live host daemon lends (the boot labels the mapping); {} otherwise (as
        before)."""
        mine = self._hs_reader(reader) and ar.node == reader.node and not ar.owner.lost
        sock = self._hs_socket(ar.owner) if mine else None
        return {"shared": {"socket": sock, "boot": ar.owner.boot}} if sock else {}

    # ------------------------------------------------------------------ the needs of the core switches for another engine
    def _engine_needs(self, pol, paths, gpus) -> list:
        """ENGINE_NEEDS, against the participants' facts and the settings: each such switch that is on is left on where
        its needs hold, else turned off (idle). One row per switch on, printed: (feature, on / idle, why)."""
        rows = []
        for name, needs in ENGINE_NEEDS.items():
            if not getattr(pol, name):
                continue
            unmet = [self._need_text(n) for n in needs if not self._need_holds(n, pol, paths, gpus)]
            if unmet:
                setattr(pol, name, type(getattr(pol, name))())  # (off: False, or an empty tuple)
            rows.append((f"engine_switch@{name}", "idle" if unmet else "on",
                         ("needs " + "; ".join(unmet)) if unmet else "its needs hold"))
        for f, state, why in rows:
            print(f"[atrium-svc] feature | {f} | {state} | {why}", flush=True)
        return rows

    @staticmethod
    def _need_holds(need, pol, paths, gpus) -> bool:
        kind, a, b = need
        if kind == "fact":
            return any(p.role == a and p.declares(b) for p in gpus)
        return getattr(pol if kind == "policy" else paths, a) == b

    @staticmethod
    def _need_text(need) -> str:
        kind, a, b = need
        return f"a {a} that declares {b}" if kind == "fact" else f"{a} = {b!r}"
