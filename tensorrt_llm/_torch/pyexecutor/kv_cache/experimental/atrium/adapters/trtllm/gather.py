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
"""Whole-head ranks reading head slices: landings whose blocks sit in an attention-TP instance's host domain.

The instance's host domain is a **gang** (``atrium.service.instance``): block slot s is slot s of every member's arena,
each member holding its head slice there. A whole-head ctx rank lands such blocks in two steps per chunk of blocks:

1. **stage**: every member's slices of the chunk are read into a staging store on this GPU (NIC reads for an arena
   of another generation node, copy engines otherwise), member m's slices at staging slots ``[m * n, (m + 1) * n)``;
2. **gather**: the staging store is copied into the landing's pages by the conversion plan of ``atrium.blocks``
   (the members' layout -> this rank's layout), on the landing's stream.

A chunk is as many blocks as the staging store holds (``TRTLLM_ATRIUM_STAGE_MB``, default 512). One landing at a time
uses the staging store; the rank's other gang landings wait for it.

**Layouts of the TensorRT-LLM KVCM v2.** A pool slot is the pool's buffers one after the other (per buffer: one layer's
K or V, ``[head][token][dim]``, HND). An attention-TP rank holds ``heads / members`` consecutive heads of every buffer,
so its buffer is the contiguous part ``member`` of ``members`` equal parts of the whole-head buffer. ``tp_layouts``
describes an instance that way (one ``atrium.blocks`` "layer" per buffer, ``members`` "heads" of the part's bytes);
``reader_layout`` describes a whole-head rank in the same compat class from its own pools. The backend names its pools'
buffers with ``kv_buffers()``: ``{layer group: [[(buffer key, bytes) in slot order] per pool]}``; a buffer key is
anything that is the same for the same buffer on every rank (layer id, role)."""

import hashlib
import os
from typing import Dict, List, Optional

import numpy as np

from ...blocks import Layout, MemberSpec, Pool, plan
from ...blocks.spec import LayerKV
from ...service import protocol as P

from . import transport as T

__all__ = ["GangLanding", "GangReader", "reader_layout", "tp_layouts"]

STAGE_MB = int(os.environ.get("TRTLLM_ATRIUM_STAGE_MB", "512"))


def _key(k) -> tuple:
    return tuple(k) if isinstance(k, (list, tuple)) else (k,)


def _ids(buffers) -> Dict[tuple, int]:
    """Buffer key -> logical layer id: a 48-bit hash of the key, so that two ranks name the same buffer alike whatever
    else they hold."""
    out = {}
    for pools in buffers.values():
        for pool in pools:
            for k, _ in pool:
                kk = _key(k)
                out[kk] = int.from_bytes(hashlib.blake2b(repr(kk).encode(), digest_size=6).digest(), "little")
    if len(set(out.values())) != len(out):
        raise ValueError("two buffer keys hash alike")
    return out


def tp_layouts(buffers, members: int) -> Dict[int, Layout]:
    """The layout of an attention-TP instance of ``members`` ranks whose rank holds ``buffers`` (its own part of
    every buffer: part ``member`` of ``members`` equal parts), per layer group."""
    ids = _ids(buffers)
    out = {}
    for lg, pools in buffers.items():
        layers, pl = [], []
        for pool in pools:
            for k, nb in pool:
                layers.append(LayerKV(ids[_key(k)], int(members), int(nb), ("K",)))
            pl.append(Pool(tuple(ids[_key(k)] for k, _ in pool), "LRHT"))
        mem = tuple(MemberSpec(tuple((l.layer, m, m + 1) for l in layers), tuple(pl)) for m in range(int(members)))
        out[int(lg)] = Layout(1, tuple(sorted(layers, key=lambda l: l.layer)), mem, f"tp{members}")
    return out


def reader_layout(src: Layout, buffers, lg: int) -> Layout:
    """This (whole-head) rank's layout of layer group ``lg`` in the compat class of ``src`` (an instance's layout from
    ``tp_layouts``): its own pools, every buffer whole. Raises if its buffers are not the instance's, whole."""
    ids = _ids(buffers)
    by_id = {l.layer: l for l in src.layers}
    pl, seen = [], set()
    for pool in buffers[lg]:
        lids = []
        for k, nb in pool:
            i = ids.get(_key(k))
            l = by_id.get(i)
            if l is None or int(nb) != l.heads * l.row_bytes:
                raise ValueError(f"layer group {lg}: buffer {k!r} ({nb} B) is not a whole one of the source's "
                                 f"({None if l is None else l.heads * l.row_bytes} B)")
            lids.append(i)
            seen.add(i)
        pl.append(Pool(tuple(lids), "LRHT"))
    if seen != set(by_id):
        raise ValueError(f"layer group {lg}: buffers {sorted(set(by_id) - seen)} of the source are not here")
    spec = MemberSpec(tuple((l.layer, 0, l.heads) for l in src.layers), tuple(pl))
    return Layout(src.tpb, src.layers, (spec,), "reader")


class GangReader:
    """A whole-head rank's reader of gang sources (one per rank)."""

    def __init__(self, rank):
        self.rank = rank
        self.stage_bytes = STAGE_MB << 20
        self.owner: Optional["GangLanding"] = None  # the landing using the staging store
        self._tpl: Dict[tuple, object] = {}
        self._buffers = None
        #: readable attention-TP instances: their location id -> {"layout": {lg: doc}, "members": [{name,
        #: nic: the member's NIC description, its KV pools among it}]}: a landing reads each member's slices from its
        #: HBM over the NIC into the staging store and gathers them like a host domain's
        self.vram: Dict[int, dict] = {}

    def on_ready(self, arenas: dict, instance_vram: Optional[dict] = None) -> None:
        """READY: the member arenas of every gang carry their pools' slot bytes (the slices'), for mapping them; the
        readable instances, their members' GPU pools."""
        self._tpl.clear()
        self.vram = {}
        for loc, info in (instance_vram or {}).items():
            lay = {int(lg): Layout.from_doc(d) for lg, d in (info.get("layout") or {}).items()}
            members = []
            for m, mem in enumerate(info.get("members") or ()):
                nic = mem.get("nic") or {}
                members.append({"owner": f"vram:{mem.get('name', m)}", "nic": nic.get("meta"), "nic2": nic.get("meta2"),
                                "vram": nic.get("pools"), "name": mem.get("name"), "boot": mem.get("boot"),
                                "pools": {str(lg): [L.pool_bytes(m, p) for p in range(len(L.members[m].pools))]
                                          for lg, L in lay.items()}})
            self.vram[int(loc)] = {"layout": info.get("layout") or {}, "members": members}
        for a in arenas.values():
            if not a.get("gang") or not a.get("layout"):
                continue
            lay = {int(lg): Layout.from_doc(d) for lg, d in a["layout"].items()}
            for m, ai in enumerate(a["gang"]):
                e = arenas.get(int(ai))
                if e is not None:
                    e["pools"] = {str(lg): [L.pool_bytes(m, p) for p in range(len(L.members[m].pools))]
                                  for lg, L in lay.items()}

    def is_gang(self, arena) -> bool:
        a = self.rank.arenas.get(int(arena)) if arena is not None else None
        return bool(a is not None and a.get("gang"))

    def is_vram(self, src_loc, arena) -> bool:
        """A readable instance's GPU pages (head slices in its members' HBM)."""
        return arena is None and int(src_loc) in self.vram

    def template(self, gang: int, lg: int, vram_loc: Optional[int] = None):
        key = (int(gang), int(lg)) if vram_loc is None else (("vram", int(vram_loc)), int(lg))
        t = self._tpl.get(key)
        if t is None:
            if vram_loc is None:
                doc = (self.rank.arenas[int(gang)].get("layout") or {}).get(str(lg))
            else:
                doc = (self.vram[int(vram_loc)]["layout"] or {}).get(str(lg))
            if doc is None:
                raise RuntimeError(f"gang {gang if vram_loc is None else ('instance', vram_loc)}: no layout of layer "
                                   f"group {lg}")
            src = Layout.from_doc(doc)
            if self._buffers is None:
                self._buffers = self.rank.be.kv_buffers()
            t = self._tpl[key] = plan(src, reader_layout(src, self._buffers, int(lg)))
        return t

    def split(self, plan_: dict, stream) -> Optional["GangLanding"]:
        """Takes the gang sources out of a landing's copy plan ({(src loc, arena): {lg: ([dst], [src])}}); returns
        their GangLanding, or None when the plan reads no gang."""
        keys = [k for k in plan_ if (k[1] is not None and self.is_gang(k[1])) or self.is_vram(k[0], k[1])]
        if not keys:
            return None
        items = []
        for k in keys:
            for lg, (d, s) in plan_.pop(k).items():
                items.append((int(k[0]), None if k[1] is None else int(k[1]), int(lg), np.concatenate(d),
                              np.concatenate(s)))
        return GangLanding(self, items, stream)


class GangLanding:
    """The gang share of one landing: chunks of (stage, gather), driven by ``advance`` from the landing checks."""

    def __init__(self, reader: GangReader, items, stream):
        self.r = reader
        self.stream = stream
        self.steps = []
        rank = reader.rank
        for src_loc, gang, lg, dst, src in items:
            if gang is None:  # a readable instance's HBM: instance slot s = slot s of every member's pool
                # (each member's pages read over the NIC: transport.INSTANCE_GPU)
                if T.transport(T.INSTANCE_GPU, rank._source(src_loc, None)[1], rank.cfg.gen_host_path) != T.NIC:
                    raise RuntimeError(f"instance location {src_loc}: no path to its members' pages from here")
                slots = src
                t = reader.template(-1, lg, vram_loc=src_loc)
                members = list(reader.vram[int(src_loc)]["members"])
                pools = [m["pools"][str(lg)] for m in members]
            else:
                _, slots = P.split_global_slot(src)
                t = reader.template(gang, lg)
                members = [int(x) for x in rank.arenas[gang]["gang"]]
                pools = [rank.arenas[a]["pools"][str(lg)] for a in members]
            if any(p != pools[0] for p in pools):
                raise RuntimeError(f"gang {gang}: members' slices differ in size {pools}")
            per = len(members) * sum(pools[0])
            n = max(1, reader.stage_bytes // max(1, per))
            for i in range(0, dst.size, n):
                self.steps.append((src_loc, members, lg, pools[0], t, dst[i:i + n], np.asarray(slots[i:i + n])))
        self.i = 0
        self.state = "post"
        self.nic: List[object] = []
        self.failed = 0
        self.ev = None
        self.store = None
        self.cur = None
        self.chunks = len(self.steps)

    def advance(self) -> str:
        """One poll: "busy", "done" or "failed" (a NIC read failed)."""
        r, rank = self.r, self.r.rank
        be = rank.be
        while True:
            if self.state == "post":
                if self.i >= len(self.steps):
                    self._free()
                    return "done"
                if r.owner is not None and r.owner is not self:
                    return "busy"
                r.owner = self
                src_loc, members, lg, pools, t, dst, slots = self.steps[self.i]
                n = int(dst.size)
                self.store = be.stage_store({lg: pools}, {lg: n * len(members)})
                stage = {m: np.arange(m * n, (m + 1) * n, dtype=np.int64) for m in range(len(members))}
                self.nic = []
                if members and isinstance(members[0], dict):  # (an instance's HBM: each member's pools over the NIC)
                    for m, desc in enumerate(members):
                        self.nic.append(be.nic_transfer("read", self.store, {lg: stage[m]}, desc,
                                                        {lg: np.asarray(slots, np.int64)}))
                    rank.counters["gather_vram_reads"] += len(members)
                else:
                    cp = {(src_loc, a): {lg: ([stage[m]], [slots])} for m, a in enumerate(members)}
                    rank._copy_into(self.store, cp, self.nic, stream=self.stream)
                self.cur = (lg, t, dst, stage)
                self.state = "read"
            if self.state == "read":
                if self.nic:
                    self.nic, f = rank._nic_poll(self.nic)
                    self.failed += f
                    if self.nic:
                        return "busy"
                if self.failed:
                    self._free()
                    return "failed"
                lg, t, dst, stage = self.cur
                be.gather(be.gpu_store(), {lg: dst}, self.store, {lg: stage}, {lg: t}, stream=self.stream)
                self.ev = rank._record_on(self.stream)
                self.state = "gather"
            if self.state == "gather":
                if not be.done(self.ev):
                    return "busy"
                be.destroy(self.ev)
                self.ev = None
                self.i += 1
                self.state = "post"

    def abort(self) -> None:
        """The landing ends early: NIC reads drained, the gather synced, the staging store given back."""
        rank = self.r.rank
        if self.nic:
            rank._nic_drain(self.nic)
            self.nic = []
        if self.ev is not None:
            rank.be.sync(self.ev)
            rank.be.destroy(self.ev)
            self.ev = None
        self._free()

    def _free(self) -> None:
        if self.r.owner is self:
            self.r.owner = None
        self.store = None
