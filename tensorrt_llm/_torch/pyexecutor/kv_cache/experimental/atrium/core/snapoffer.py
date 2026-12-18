# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Superseded window snapshots a ctx GPU's process may drop on its own: the reclaimable room of its landing admission
(TensorRT-LLM: TRTLLM_ATRIUM_LAND_RECLAIMABLE, adapters/trtllm/landadmit.py).

A superseded snapshot (a newer one further along its chain serves every resume it serves but the branches it holds;
not a fork point) is the cheapest unit to reclaim: the reclaim order takes it first. A location whose process declared
it (``snap_offers``) is offered its superseded snapshots nothing reads (``snap_offer``): not leased, not moving, not a
secondary candidate, with their slots known. The process counts an offered snapshot's pages as free when it admits a
landing and drops it, the moment a landing it admits on them needs its pages, without asking; it reports the drop
afterwards (``drop_local_snaps``, the lost-page semantics of the local reclaim). Until gone, an offered snapshot:
- is never moved (``Directory._targets_for`` gives it no target): a drop may take it, a demotion may not, so no move
  ever reads pages its process may let go;
- is read only once its process confirmed it: a plan that reads it names it in its lease (``secure_snap``), and the
  read waits until the process answered that it still holds the snapshot and took it out of its offer (``secured``:
  the snapshot is an ordinary one again). A process that dropped it first answers no, and the plan fails (the request
  computes, as a read of an offered copy that went);
- is left out of the offer while a lease or a move holds it (the answer to its securing is under way).
None of it runs at a location whose process did not declare it: its snapshots are never marked offered."""
from __future__ import annotations


class SnapOffers:
    """A mixin of ``Directory``: the offer of superseded snapshots (see the module)."""

    def snap_offers(self, location, on: bool) -> None:
        """Whether the process at ``location`` takes the offer of its superseded snapshots (its hello declared it)."""
        locs = self.__dict__.setdefault("_snap_offer_locs", set())
        if on:
            locs.add(location)
        else:
            locs.discard(location)

    def snap_offer(self, location, now=None):
        """The snapshots offered at ``location``, oldest use first: those offered before and still idle, and every
        superseded one nothing reads (marked offered here). [] where the process did not declare it."""
        if location not in self.__dict__.get("_snap_offer_locs", ()):
            return []
        if now is not None:
            self.now = now
        self.calls["snap_offer"] += 1
        st = self.ls[location]
        if st.lost:
            return []
        out = []
        for sn in st.snaps:
            if sn.busy() or sn.slots is None:
                continue  # (a read or a move holds it: its securing is under way, or it is not offered)
            if not sn.offered:
                if not sn.succ or self._fork_valued(sn):
                    continue
                sn.offered = True
                self.counters["snap_offered"] += 1
            out.append(sn)
        return out

    def _snap_secure(self, lease) -> None:
        """``acquire``: a plan that reads an offered snapshot names it in its lease; the read waits for its process."""
        sn = lease.snap
        if sn is not None and sn.offered:
            lease.secure_snap = sn

    def _snap_secured(self, lease, location, ok: bool) -> None:
        """``secured``: the process at ``location`` answered for the lease's offered snapshot there: ok = it still holds
        it and took it out of its offer (an ordinary snapshot again; offered anew only by a later offer)."""
        sn = lease.secure_snap
        if sn is None or sn.loc.loc is not location:
            return
        lease.secure_snap = None
        if ok:
            sn.offered = False
        else:
            self.counters["snap_secure_failed"] += 1

    def drop_local_snaps(self, location, slots, now=None):
        """The process at ``location`` dropped these window slots of offered snapshots on its own (a landing took
        their pages): those snapshots go (reason "local"); slots of a snapshot not offered are ignored. Returns the
        orders, none for ``location`` (its process let the pages go)."""
        if now is not None:
            self.now = now
        self.calls["drop_local_snaps"] += 1
        lost = {int(x) for x in slots}
        st = self.ls[location]
        drops = []
        for sn in [sn for sn in st.snaps if sn.offered and sn.slots is not None and
                   any(int(v) in lost for v in sn.slots)]:
            self._drop_snap(sn, "local", drops)
            self.counters["snap_local_drops"] += 1
        if drops:
            self.version += 1
        return [d for d in drops if d.loc is not location]
