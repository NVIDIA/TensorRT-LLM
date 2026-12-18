# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validated reads: what the service does with export epochs when it runs
with ``--validate-export-epoch``.

Labels. A copy's blocks carry a label (``protocol.SlotList.e``): the export epoch its owner's process reported those
bytes under, interned with that process's ``source_process``. A GPU owner reports it with the bytes (PREFILL, CLAIM,
the DONE of a pull into it); a host arena's blocks written by a move take the arena owner's epoch as the service knew
it when it reserved the slots, before anything was written there.

Grants. A read of blocks whose owner exports with an epoch (it declares ``export_epoch``) is granted only with their
labels: PLAN loads, PLAN replace parts and the moves another process reads carry ``epochs``, {owner name:
{source_process, export_epoch}}, and the reader uses the bytes only if the owner's word still holds that value after
its data reads. It is not granted (a plan computes; a move is given up) when a block has no label, when one owner's
blocks were reported under different values, when the label is older than the owner's latest value (the read would
fail its check), when the owner's blocks are a group's (an instance's GPU or gang: one label per member is not
reported yet), or when the reader does not check (it does not declare ``export_epoch``). An owner that does not export
with an epoch is read as before.

Settlement. Every grant stays open until its reader's terminal report: the request's LANDED (ok or not) for its plan
and its replace parts, a move's DONE (not "hung"; a hung move's "ended"). A drop of blocks an open grant reads, whose
owner's word still holds the granted value, invalidates first: a GPU drop is marked ``invalidate_export`` (the owner
increments before it frees the pages); a host arena's blocks are kept out of the free list and the arena's owner is
sent ``ORDERS.invalidate_export``, and they go back once its FREE shows its word past the granted value or the grant
settles, whichever comes first.

Off, nothing here runs, no label is made and every message is as before."""

from typing import Dict, Optional, Tuple

import numpy as np

from . import hungmoves
from . import protocol as P
from .instance import Gang

__all__ = ["ExportEpochs"]


class ExportEpochs:
    """A mixin of ``AtriumService`` (service.py)."""

    def _epoch_init(self) -> None:
        self._epoch_labels = []  # label id -> (source_process, export_epoch)
        self._epoch_ids: Dict[Tuple[bytes, int], int] = {}
        #: open grants: key ("plan", the request's record: one attempt, its loads and replace parts) / ("move", move id)
        #: -> [(location id, owner, granted epoch, slots)]
        self._open_grants: Dict[tuple, list] = {}
        #: a move into host slots: the labels its blocks take, from when the slots were reserved (move id -> labels)
        self._move_labels: Dict[int, np.ndarray] = {}
        #: host blocks an unsettled grant may still read, out of the free list: [owner, highest granted epoch, layer
        #: group, slots, grant keys]
        self._quarantine: list = []

    def _epoch_label(self, sp: bytes, ep: int) -> int:
        key = (bytes(sp), int(ep))
        i = self._epoch_ids.get(key)
        if i is None:
            i = self._epoch_ids[key] = len(self._epoch_labels)
            self._epoch_labels.append(key)
        return i

    @staticmethod
    def _epoch_of(msg) -> Optional[Tuple[bytes, int]]:
        re = msg.get("read_epoch")
        return None if not re else (bytes(re["source_process"]), int(re["export_epoch"]))

    # ------------------------------------------------------------------------------------------ labels
    def _labelled(self, p, msg, slots):
        """``slots`` (a SlotList) labelled with the epoch participant ``p`` reports its bytes under in ``msg`` (its
        "read_epoch"); unchanged when validation is off, ``p`` does not export with an epoch, or the report carries
        none or another process's."""
        if not self.validate_epoch or p is None or p.epoch is None or slots is None:
            return slots
        got = self._epoch_of(msg)
        if got is None or got[0] != p.epoch[0]:
            self.counters["epoch_report_missing" if got is None else "epoch_report_foreign"] += 1
            return slots
        slots.e = np.full(len(slots), self._epoch_label(*got), np.int64)
        return slots

    def _labelled_host(self, slots):
        """Host slots a move wrote, labelled per block with their arena owner's epoch as the service knows it."""
        if not self.validate_epoch or slots is None:
            return slots
        ar = P.split_global_slot(np.asarray(slots, np.int64))[0]
        e = np.full(len(slots), -1, np.int64)
        for a in np.unique(ar):
            arena = self.arenas[int(a)]
            if not isinstance(arena, Gang) and arena.owner.epoch is not None:
                e[ar == a] = self._epoch_label(*arena.owner.epoch)
        if (e >= 0).any():
            slots.e = e
        return slots

    def _reserve_labels(self, mv_id: int, dst_slots) -> None:
        """A move into host slots ``dst_slots`` (just reserved): the labels its blocks will take, the arena owners'
        epochs as the service knows them now."""
        if not self.validate_epoch:
            return
        e = self._labelled_host(P.SlotList(dst_slots)).e
        if e is not None:
            self._move_labels[mv_id] = e

    def _reserved_labels(self, mv_id: int, slots):
        """``slots`` (a move's host destination, done) with the labels kept at its reservation; the entry goes."""
        e = self._move_labels.pop(mv_id, None) if self._move_labels else None
        if e is not None and len(e) == len(slots):
            slots.e = e
        return slots

    def _epoch_advance(self, p, msg, out) -> None:
        """FREE "read_epoch": ``p``'s word advanced (a value of another process, or not newer, is ignored)."""
        got = self._epoch_of(msg)
        if got is None or p.epoch is None or got[0] != p.epoch[0] or got[1] <= p.epoch[1]:
            return
        p.epoch = got
        self.counters["epoch_advances"] += 1
        # grants under an older value cannot validate any more: nothing they read needs keeping
        for key in [k for k, ents in self._open_grants.items() if all(o is p and ep < got[1] for _, o, ep, _ in ents)]:
            del self._open_grants[key]
        if self._quarantine:
            self._release_quarantine(lambda q: q[0] is p and q[1] < got[1], out)

    # ------------------------------------------------------------------------------------------ grants
    def _copy_labels(self, run, a, b, st) -> Optional[np.ndarray]:
        """Labels of blocks [a, b) of ``run`` at location state ``st`` (-1: none), as ``_copy_slots`` finds the slots;
        None when no copy there has any, or validation is off."""
        if not self.validate_epoch:
            return None
        out, seen = np.full(b - a, -1, np.int64), False
        for c in run.ext:
            if c.loc is not st or c.b <= a or c.a >= b or c.slots is None or getattr(c.slots, "e", None) is None:
                continue
            x, y = max(a, c.a), min(b, c.b)
            out[x - a:y - a] = c.slots.e[x - c.a:y - c.a]
            seen = True
        return out if seen else None

    def _src_labels(self, mv) -> Optional[np.ndarray]:
        """Labels of a move's source blocks (``_src_slots``'s); None when validation is off."""
        if not self.validate_epoch:
            return None
        if mv.kind == "fa":
            return self._copy_labels(mv.run, mv.a, mv.b, self.core.ls[mv.src])
        return getattr(mv.snap.slots, "e", None)

    def _owners_of(self, loc_id: int, slots) -> Optional[list]:
        """Per block, the participant whose process owns its bytes at location ``loc_id`` (a GPU location's rank, a
        host block's arena owner); None for a group's blocks (an instance's GPU or its gang arena)."""
        q = self.by_loc.get(loc_id)
        if q is not None:
            if q.instance and len(self.instances.get(q.instance["name"], ())) > 1:
                return None
            return [q] * len(slots)
        ar = P.split_global_slot(np.asarray(slots, np.int64))[0]
        out = []
        for a in ar.tolist():
            arena = self.arenas[int(a)]
            if isinstance(arena, Gang):
                return None
            out.append(arena.owner)
        return out

    def _grant(self, reader, loc_id: int, slots, labels) -> Tuple[bool, Optional[dict]]:
        """Whether ``reader`` may be granted a read of ``slots`` (labels ``labels``) at location ``loc_id``, and the
        grant's "epochs" (None: nothing to check). Off: (True, None)."""
        if not self.validate_epoch:
            return True, None
        owners = self._owners_of(loc_id, slots)
        if owners is None:
            q = self.by_loc.get(loc_id)
            if q is not None:
                group = list(self.instances.get(q.instance["name"], ()))
            else:
                arenas = [self.arenas[int(a)] for a in np.unique(P.split_global_slot(np.asarray(slots, np.int64))[0])]
                group = [m.owner for a in arenas for m in (a.members if isinstance(a, Gang) else [a])]
            if all(m.epoch is None for m in group):
                return True, None
            return self._refuse_grant("group")
        exporting = {id(o): o for o in owners if o.epoch is not None}
        if not exporting:
            return True, None
        if not reader.declares(P.CAP_EXPORT_EPOCH):
            return self._refuse_grant("reader")
        if labels is None:
            return self._refuse_grant("unlabelled")
        epochs = {}
        for o in exporting.values():
            mine = np.asarray([lab for lab, ow in zip(np.asarray(labels).tolist(), owners) if ow is o], np.int64)
            ids = np.unique(mine)
            if (ids < 0).any():
                return self._refuse_grant("unlabelled")
            if ids.size > 1:
                return self._refuse_grant("mixed")
            sp, ep = self._epoch_labels[int(ids[0])]
            if sp != o.epoch[0]:
                return self._refuse_grant("foreign")
            if ep < o.epoch[1]:
                return self._refuse_grant("stale")
            epochs[o.name] = {"source_process": sp, "export_epoch": ep}
        self.counters["epoch_grants"] += 1
        return True, epochs

    def _epoch_record(self, key: tuple, loc_id: int, slots, epochs: Optional[dict]) -> None:
        """A grant sent: open until ``_epoch_settle(key)``."""
        if not epochs:
            return
        owners = self._owners_of(loc_id, slots)
        s = np.asarray(slots, np.int64)
        for o in {id(o): o for o in owners}.values():
            if o.name in epochs:
                mine = np.fromiter((ow is o for ow in owners), bool, len(owners))
                self._open_grants.setdefault(key, []).append((loc_id, o, int(epochs[o.name]["export_epoch"]), s[mine]))

    def _epoch_settle(self, key: tuple, out) -> None:
        """The reader's terminal report of grant ``key``: it reads nothing more under it."""
        if self._open_grants.pop(key, None) is None:
            return
        self.counters["epoch_grants_settled"] += 1
        if self._quarantine:
            self._release_quarantine(lambda q: key in q[4] and not (q[4] - {key}) & set(self._open_grants), out)

    def _open_over(self, loc_id: int, slots) -> Dict[str, tuple]:
        """{owner name: (owner, highest granted epoch, grant keys)} of the open grants that read any of ``slots`` at
        location ``loc_id`` and that the owner's word still validates."""
        out = {}
        s = np.asarray(slots, np.int64)
        for key, ents in self._open_grants.items():
            for lid, o, ep, sl in ents:
                if lid != loc_id or o.epoch is None or ep < o.epoch[1] or not np.isin(sl, s).any():
                    continue
                prev = out.get(o.name)
                out[o.name] = (o, max(ep, prev[1]) if prev else ep, (prev[2] if prev else set()) | {key})
        return out

    def _drop_invalidates(self, p, slots) -> bool:
        """A drop of GPU pages ``slots`` of ``p``'s location: whether the owner must increment before it frees them."""
        if not self.validate_epoch or not self._open_grants:
            return False
        if self._open_over(p.loc_id, slots):
            self.counters["epoch_drop_invalidates"] += 1
            return True
        return False

    def _host_drop_kept(self, d, lg, per) -> Optional[np.ndarray]:
        """A host drop: the slots an open grant may still read are kept out of the free list (their arena owners are
        told to increment: ORDERS ``invalidate_export``); the rest, to free now (all of them when none is read)."""
        s = np.asarray(d.slots, np.int64)
        if not self.validate_epoch or not self._open_grants:
            return s
        over = self._open_over(d.loc.id, s)
        if not over:
            return s
        ar = P.split_global_slot(np.where(s >= 0, s, 0))[0]
        free = np.ones(s.size, bool)
        for name, (o, ep, keys) in over.items():
            read = np.zeros(s.size, bool)
            for lid, ow, _, sl in (e for k in keys for e in self._open_grants[k]):
                if lid == d.loc.id and ow is o:
                    read |= np.isin(s, sl)
            mine = read & (s >= 0) & np.fromiter((self.arenas[int(a)].owner is o for a in ar), bool, s.size)
            if mine.any():
                self._quarantine.append([o, ep, lg, s[mine], set(keys)])
                free &= ~mine
                per.setdefault(o.name, {"moves": [], "drops": []})["invalidate_export"] = True
                self.counters["epoch_host_blocks_kept"] += int(mine.sum())
        if not free.all():
            hungmoves.recap(self, s[~free])
        return s[free]

    def _still_owned(self, q) -> bool:
        """Whether quarantined entry ``q``'s blocks are still in the arenas it took them from: their owner is the same
        process (a new process under its name reset the arena, which hands those slots out afresh)."""
        return all(self.arenas[int(a)].owner is q[0] for a in np.unique(P.split_global_slot(q[3])[0]).tolist())

    def _release_quarantine(self, done, out) -> None:
        """Quarantined host blocks for which ``done(entry)`` holds go back to their arenas; an entry whose arena was
        rebuilt since goes without freeing anything."""
        keep = []
        for q in self._quarantine:
            if not self._still_owned(q):
                self.counters["epoch_host_blocks_rebuilt"] += int(q[3].size)
            elif done(q):
                self._free_host(q[2], q[3])
                hungmoves.recap(self, q[3])
                self.counters["epoch_host_blocks_back"] += int(q[3].size)
            else:
                keep.append(q)
        if len(keep) < len(self._quarantine):
            self._quarantine = keep
            self._retry_slot_waits(out)

    def _epoch_held(self, node) -> Dict[int, int]:
        """{layer group: slots} quarantined in the arenas of ``node`` (out of its capacity, like hung moves')."""
        out = {}
        for q in self._quarantine:
            o, _, lg, s, _ = q
            if not self._still_owned(q):
                continue
            a = P.split_global_slot(s)[0]
            for ai in np.unique(a).tolist():
                if self.arenas[ai].node == node and not self.arenas[ai].owner.lost:
                    out[lg] = out.get(lg, 0) + int((a == ai).sum())
        return out

    def _refuse_grant(self, why: str) -> Tuple[bool, None]:
        self.counters[f"epoch_grant_refused_{why}"] += 1
        return False, None

    # ------------------------------------------------------------------------------------------ relays
    def _epoch_meta(self, p) -> dict:
        """``{"read_epoch": its hello's metadata}`` for a participant that exports with an epoch, validation on; {}
        otherwise (the message as before)."""
        return ({"read_epoch": p.read_epoch} if self.validate_epoch and p is not None and p.read_epoch is not None
                else {})
