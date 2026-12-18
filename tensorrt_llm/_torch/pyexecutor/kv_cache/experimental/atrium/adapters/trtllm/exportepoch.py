# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A rank's export epoch (opt-in, ``TRTLLM_ATRIUM_EXPORT_EPOCH=1``). Mixed into ``AtriumRank``.

It engages where the capability record says a rank exports alone (``caps.Capabilities.epoch_exports``: not a member of
an attention-TP instance, whose memory the service reads as a group's). Off, or idle, nothing here runs and every
message is as before.

Exporter. The process owns one 8-byte word (``epochio``: pinned host memory, registered with its NIC agents and
FABRIC-exported), set once to a random first value. The hello declares ``export_epoch`` and carries ``read_epoch``
(source process, the word's address and registrations, its value); FREE carries the value on every report; PREFILL and
CLAIM carry the value captured when their pages were read (on the executor thread, before anything could return them)
and the DONE of a pull the value its lent pages are reported under. Before a page another process may still read under
the current value goes back to the engine, the word advances (``_epoch_invalidate``): a degrade, a re-hello of this
process, a drop the directory marks ``invalidate_export``, a local reclaim, a cache the engine frees after its pages
were reported, a takeover that fails, and the close; ``ORDERS.invalidate_export`` advances it for the host arena. An
advance is needed only when a value was reported since the last one (a grant under the current value needs that
report): a page reported under an older value cannot validate any more. Each advance is reported by a FREE at once.

Reader. A rank that declares ``export_epoch`` is granted reads with ``epochs`` ({owner: source process, export
epoch}). Once every data transfer of a landing (copy engines, NIC reads) or of a move it reads (a pull, a host read)
has completed, it reads each owner's word: a copy-engine copy queued after the data on the same stream for an owner
read over the fabric, a NIC READ posted after the last data completion for one read over the NIC, its own word for
itself. A word that is not the granted value (or a process that is not the granted one, or a read that fails) fails
the landing (LANDED ok false, ``why`` "epoch": the request computes) or the move (DONE ok false), before the engine or
the directory can use the bytes.

Retention. With the switch, a landing or move whose NIC transfers are still running after the drain keeps its
destination (the receive cache, a pull's lent pages, a word read's scratch slot) until they end
(``_epoch_kept_poll``), whatever failed it."""

import functools
import os
from typing import Optional

from ...mover.epoch import EpochWord
from ...service import protocol as P

__all__ = ["ExportEpochs"]


class ExportEpochs:
    """The export epoch of ``AtriumRank`` (a mixin: its state is the rank's)."""

    # ------------------------------------------------------------------------------ state
    def _epoch_init(self) -> None:
        caps = self.cfg.caps
        #: TRTLLM_ATRIUM_EXPORT_EPOCH=1 (caps.SWITCHES), where it engages
        self.export_epoch = (os.environ.get("TRTLLM_ATRIUM_EXPORT_EPOCH", "0") == "1"
                             and (caps.epoch_exports if caps is not None else not self.cfg.instance))
        self._ep = None  # once open: (identity, EpochWord, the hello's read_epoch metadata)
        self._ep_io = None
        #: a value reported since the last advance: [by a GPU page report (PREFILL, CLAIM, DONE), by hello / FREE]
        self._ep_dirty = [False, False]
        self._ep_hellos = 0
        self._ep_free_due = False
        #: owner name -> its read_epoch (READY): where its word is
        self._ep_meta = {}
        #: move id -> [epochs, sources, word reads or None]: a pull or a host read checked before its DONE
        self._ep_moves = {}
        #: [NIC handles, events, release, what]: destinations kept until their transfers end
        self._ep_kept = []

    def _epoch_io(self):
        if self._ep_io is None:
            make = getattr(self.be, "epoch_io", None)
            if make is not None:
                self._ep_io = make()
            else:
                from .epochio import DeviceWordIO

                self._ep_io = DeviceWordIO(self.be)
        return self._ep_io

    # ------------------------------------------------------------------------------ exporter
    def _epoch_open(self) -> bool:
        """The process's word, at its first hello (its NIC agents exist): False when it cannot be made (the rank then
        neither declares nor checks anything)."""
        io = self._epoch_io()
        try:
            ident = io.identity()
            local, address, reg = io.open_word()
            word = EpochWord(local)
            word.start(ident)
        except Exception as exc:  # noqa: BLE001 - the rank runs as without the switch
            self.export_epoch = False
            self.counters["epoch_open_failed"] += 1
            self._log("error", f"export epoch not opened ({exc!r}): this rank exports and reads without one")
            return False
        self._ep = (ident, word, {"source_process": ident.source_process, "epoch_address": int(address),
                                  "epoch_registration": reg})
        self._log("info", f"export epoch: first value {ident.first}, {len(reg.get('nic') or ())} NIC registrations, "
                          f"{'a' if reg.get('fabric') else 'no'} FABRIC segment")
        return True

    def _epoch_hello(self, msg: dict, caps: dict) -> None:
        """The hello declares export_epoch and carries read_epoch; a re-hello of this process advances first."""
        if not self.export_epoch:
            return
        if self._ep is None:
            if not self._epoch_open():
                return
            msg["nic"] = self.be.nic_desc()  # (its agents' metadata name the word's registration now)
        elif self._ep_hellos:
            self._epoch_invalidate("hello", host=True)
        self._ep_hellos += 1
        caps[P.CAP_EXPORT_EPOCH] = 1
        msg["read_epoch"] = {**self._ep[2], **self._epoch_report(host=True)}

    def _epoch_report(self, host: bool = False) -> dict:
        """The word's value for a report: a GPU page report's (PREFILL, CLAIM, the DONE of a pull) or a hello's / a
        FREE's (``host``: what the directory labels host blocks with). Read before it is marked reported; an advance
        unmarks before it increments (either order of the two threads reports a value no later release skips)."""
        v = self._ep[1].value
        self._ep_dirty[1 if host else 0] = True
        return {"source_process": self._ep[0].source_process, "export_epoch": v}

    def _epoch_capture(self) -> Optional[dict]:
        """(executor thread) The value a report of pages read now carries; None without the epoch."""
        return self._epoch_report() if self._ep is not None else None

    def _epoch_put(self, msg: dict, host: bool = False) -> None:
        if self._ep is not None:
            msg["read_epoch"] = self._epoch_report(host)

    def _epoch_invalidate(self, why: str, host: bool = False) -> bool:
        """Before pages another process may read under the current value go back (``host``: or this process's host
        arena, or everything: a degrade, a re-hello, the close): the word advances, its store complete, if a value was
        reported since the last advance (a GPU page report; with ``host`` any). True: it advanced (a FREE follows)."""
        ep = self._ep
        d = self._ep_dirty
        if ep is None or not (d[0] or host and d[1]):
            return False
        d[0] = d[1] = False
        ep[1].bump()
        self.counters["export_epoch_increments"] += 1
        self.counters[f"epoch_advance_{why}"] += 1
        self._epoch_free_soon()
        return True

    def _epoch_free_soon(self) -> None:
        if not self._ep_free_due:
            self._ep_free_due = True
            self._queue_job(("epoch_free",))

    def _job_epoch_free(self) -> None:
        """(pool thread) The advance's FREE: the directory grants no read under an older value from then on."""
        self._ep_free_due = False
        if self.ready and not self.degraded:
            self._send_free()

    def _epoch_orders(self, m: dict) -> None:
        """ORDERS: a drop marked ``invalidate_export`` (a grant of its pages is unsettled) advances before any page of
        the message goes back; the top-level ``invalidate_export`` (a host arena's unsettled drop) advances, then
        FREE."""
        if self._ep is None:
            return
        top = bool(m.get("invalidate_export"))
        if top or any(d.get("invalidate_export") for d in m.get("drops") or ()):
            self._epoch_invalidate("orders" if top else "drop", host=top)
        if top:
            self._epoch_free_soon()

    def _epoch_close(self) -> None:
        """(the rank stops) Before the host arena and the pools close."""
        self._epoch_invalidate("close", host=True)

    # ------------------------------------------------------------------------------ reader
    def _epoch_ready(self, locs: dict, arenas: dict) -> None:
        """READY: where each exporting owner's word is (its locations' and arenas' read_epoch)."""
        if not self.export_epoch:
            return
        meta = {x["name"]: x["read_epoch"] for x in locs.values() if x.get("read_epoch") and x.get("name")}
        meta.update({a["owner"]: a["read_epoch"] for a in arenas.values() if a.get("read_epoch") and a.get("owner")})
        self._ep_meta = meta

    def _epoch_grants(self, grants) -> Optional[dict]:
        """The ``epochs`` of a plan's loads (or a move) as {owner: (source process, export epoch)}: None when there is
        nothing to check (none granted, or the switch idle), False when two grants name one owner under two values
        (no single word read checks both)."""
        if not self.export_epoch or self.tpctx is not None:
            return None
        out: dict = {}
        for g in grants:
            for owner, lab in (g.get("epochs") or {}).items():
                lab = (bytes(lab["source_process"]), int(lab["export_epoch"]))
                if out.setdefault(owner, lab) != lab:
                    self.counters["epoch_grant_mixed"] += 1
                    return False
        return out or None

    def _epoch_start(self, epochs: dict, keys, stream) -> object:
        """Every data transfer from ``keys`` (sources (location, arena or None) of a copy plan) has completed: posts
        one read of each granted owner's word, by the path its data came: a copy queued on ``stream`` (behind the
        data's copies) and its event, a NIC READ, or this process's own word (read at the verdict). The reads
        ([owner, kind, granted value, slot, event or handle, value]), or False when an owner's word cannot be read
        (no metadata, another process than the grant's, a post that fails)."""
        io = self._epoch_io()
        via: dict = {}
        for key in keys:
            nic = self._needs_nic(*key)
            for owner, _ in self._read_owners(*key):
                via.setdefault(owner, set()).add("nic" if nic else "ce")
        reads: list = []
        try:
            for owner, (sp, want) in sorted(epochs.items()):
                if owner == self.cfg.name:
                    if self._ep is None or self._ep[0].source_process != sp:
                        raise RuntimeError("the grant names another process of this name")
                    reads.append([owner, "self", want, None, None, None])
                    continue
                meta = self._ep_meta.get(owner)
                if meta is None or bytes(meta["source_process"]) != sp:
                    raise RuntimeError(f"{owner}: {'no word known' if meta is None else 'another process now'}")
                kinds = via.get(owner) or {"nic" if self.be.nic and meta["epoch_registration"].get("nic") else "ce"}
                for kind in sorted(kinds):
                    if kind == "ce":
                        r = [owner, "ce", want, io.read_fabric(owner, meta, stream), None, None]
                        reads.append(r)
                        r[4] = self.be.record() if stream is None else self.be.record(stream)
                    else:
                        slot, h = io.read_nic(owner, meta)
                        reads.append([owner, "nic", want, slot, h, None])
        except Exception as exc:  # noqa: BLE001 - an unreadable word: the landing or the move fails
            self.counters["epoch_unreadable"] += 1
            if self.counters["epoch_unreadable"] <= 20:
                self._log("warning", f"an export epoch cannot be read: {exc!r}")
            self._epoch_drop(reads)
            return False
        self.counters["epoch_reads"] += len(reads)
        return reads

    def _epoch_poll(self, reads: list) -> Optional[bool]:
        """None while a word read runs; then whether every owner's word holds its granted value (a read that failed
        does not). Each read's slot goes back as soon as it has ended."""
        io = self._epoch_io()
        pending = False
        for r in reads:
            if r[1] == "self" or r[5] is not None:
                continue
            if r[1] == "ce":
                if not self.be.done(r[4]):
                    pending = True
                    continue
                self.be.destroy(r[4])
                r[5] = io.value(r[3])
            else:
                st = self.be.nic_state(r[4])
                if st not in ("DONE", "ERR"):
                    pending = True
                    continue
                r[5] = io.value(r[3]) if st == "DONE" else -1
                if st == "ERR":
                    self.counters["epoch_read_failed"] += 1
            r[4] = None
            io.release(r[3])
            r[3] = None
        if pending:
            return None
        own = self._ep[1].value if self._ep is not None else None
        bad = [r[0] for r in reads if (own if r[1] == "self" else r[5]) != r[2]]
        if bad:
            self.counters["epoch_mismatch"] += 1
            if self.counters["epoch_mismatch"] <= 20:
                self._log("warning", f"export epoch of {bad} moved past its grant: the read is not used")
        return not bad

    def _epoch_drop(self, reads) -> None:
        """Word reads no verdict waits for any more: each one still running keeps its slot until it ends."""
        io = self._epoch_io()
        for r in reads or ():
            if r[1] == "self" or r[3] is None:
                continue
            if r[4] is None:
                continue  # (a copy queued without its event: its slot is never given back)
            nic = r[1] == "nic"
            self._ep_kept.append([[r[4]] if nic else [], [] if nic else [r[4]],
                                  functools.partial(io.release, r[3]), "epoch_read"])
            r[3] = r[4] = None

    def _epoch_landing(self, st) -> Optional[bool]:
        """A landing whose transfers all completed: its owners' words read, then the verdict (None: not yet)."""
        if st.ep_check is None:
            reads = self._epoch_start(st.epochs, st.ep_keys, self._rs_stream(st.rs))
            if reads is False:
                self.counters["epoch_rejected_landings"] += 1
                return False
            st.ep_check = reads
        ok = self._epoch_poll(st.ep_check)
        if ok is None:
            return None
        st.ep_check = None
        if not ok:
            self.counters["epoch_rejected_landings"] += 1
        return ok

    # ------------------------------------------------------------------------------ moves
    def _epoch_move_start(self, mv: dict, src) -> None:
        """A pull or a host read this rank started (its transfers posted): checked before its DONE, when granted."""
        epochs = self._epoch_grants([mv]) if mv.get("op") in ("pull", "read") else None
        if not epochs:
            return
        src_loc = int(mv["src"])
        arenas = P.split_global_slot(src)[0].tolist() if src_loc in self.host_locs else [None]
        self._ep_moves[int(mv["id"])] = [epochs, [(src_loc, a) for a in sorted(set(arenas), key=str)], None]

    def _epoch_move(self, ent: list) -> Optional[bool]:
        """A move whose transfers have completed: None while its owners' words are read, then the verdict. A move
        whose transfers failed is not checked (it fails as it would)."""
        mid = ent[0]
        ep = self._ep_moves[mid]
        if ent[6] or getattr(ent[1], "error", None):
            self._epoch_move_end(mid)
            return True
        if ep[2] is None:
            ep[2] = self._epoch_start(ep[0], ep[1], None)
            if ep[2] is False:
                del self._ep_moves[mid]
                self.counters["epoch_rejected_moves"] += 1
                return False
        ok = self._epoch_poll(ep[2])
        if ok is None:
            return None
        del self._ep_moves[mid]
        if not ok:
            self.counters["epoch_rejected_moves"] += 1
        return ok

    def _epoch_move_pending(self, mid: int) -> bool:
        """(the move deadline) A word read of move ``mid`` still runs."""
        ep = self._ep_moves.get(mid) if self._ep_moves else None
        return bool(ep and ep[2] and self._epoch_poll(ep[2]) is None)

    def _epoch_move_end(self, mid: int) -> None:
        """Move ``mid`` ends without a verdict (failed, given up, degraded): its word reads still running keep their
        slots."""
        ep = self._ep_moves.pop(mid, None) if self._ep_moves else None
        if ep is not None and ep[2]:
            self._epoch_drop(ep[2])

    # ------------------------------------------------------------------------------ retention
    def _epoch_keep(self, nic: list, release, what: str) -> None:
        """A destination NIC transfers still write after their drain: ``release`` runs once they ended."""
        self._ep_kept.append([list(nic), [], release, what])
        self.counters[f"retained_{what}"] += 1

    def _epoch_kept_poll(self) -> None:
        """(every pass while one is kept) Destinations whose transfers have ended go back."""
        keep = []
        for ent in self._ep_kept:
            if ent[0]:
                ent[0], _ = self._nic_poll(ent[0])
            if ent[0] or any(not self.be.done(e) for e in ent[1]):
                keep.append(ent)
                continue
            for e in ent[1]:
                self.be.destroy(e)
            ent[2]()
            self.counters[f"retained_{ent[3]}_ended"] += 1
        self._ep_kept = keep
        self.counters["retained_open"] = len(keep)
