# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The export epoch's memory and transfers on a GPU rank: the process's word and the reads of other
processes' words, through the backend's CUDA driver, NIC agents and copy engines (``backend.KvcmBackend``).

The word lives in one pinned host segment of this process (``fabric.HostSegment``, FABRIC-exportable), mapped for the
CPU, so that the native increment (``atrium.mover.epoch``) and a reader of either transport reach the same 8 bytes:
registered with every NIC agent of the process (a NIC reader's one-sided READ) and exported as a FABRIC segment (a
copy-engine reader on the NVLink fabric imports it, ``fabric.PeerHost``, and copies the word on its landing's stream
after the data). It is never freed while the process lives.

A reader's word copies land in a scratch segment of 8-byte slots of its own (pinned host memory, registered with its
NIC agent); a slot is taken per word read and given back by its caller once that read is quiet.

A test backend provides the same calls (``epoch_io``); the rank uses this one on a ``KvcmBackend``."""

import threading
from typing import Dict, Optional, Tuple

import numpy as np

from ...mover.epoch import ExportIdentity, build_lib

from .fabric import HostSegment, PeerHost

__all__ = ["DeviceWordIO", "SLOTS"]

#: word reads a rank may have in flight (scratch slots)
SLOTS = 4096


class DeviceWordIO:
    """``KvcmBackend`` ``be``'s export word and word reads (one per rank process)."""

    def __init__(self, be):
        self.be = be
        self._word: Optional[HostSegment] = None
        self._scratch: Optional[HostSegment] = None
        self._free = list(range(SLOTS - 1, -1, -1))
        self._lock = threading.Lock()
        #: (owner, source_process) -> its word segment, imported once (kept for the process's life: a copy in flight
        #: may still read it)
        self._imports: Dict[Tuple[str, bytes], PeerHost] = {}

    @staticmethod
    def identity() -> ExportIdentity:
        return ExportIdentity()

    def open_word(self) -> Tuple[int, int, dict]:
        """(the word's address here, its address as readers name it, its registration): a host segment mapped for the
        CPU, registered with every NIC agent of the process and FABRIC-exported."""
        be = self.be
        seg = HostSegment(8, be.numa, be.device, be.cu)
        be.cu.set_access(seg.base, seg.size, [be.device], host_numa=be.numa)
        regs = []
        for agent in (be.nic, be.nic2):
            if agent is not None:
                agent.register([(seg.base, 8)], "DRAM")
                regs.append({"agent": agent.name, "meta": agent.metadata()})
        self._word = seg
        return seg.base, seg.base, {"nic": regs, "fabric": {"blob": seg.export(), "size": seg.size, "offset": 0}}

    # ------------------------------------------------------------------------------ reads
    def _slot(self) -> int:
        be = self.be
        with self._lock:
            if self._scratch is None:
                seg = HostSegment(8 * SLOTS, be.numa, be.device, be.cu)
                be.cu.set_access(seg.base, seg.size, [be.device], host_numa=be.numa)
                if be.nic is not None:
                    be.nic.register([(seg.base, 8 * SLOTS)], "DRAM")
                self._scratch = seg
            if not self._free:
                raise RuntimeError("no free export epoch read slot")
            return self._free.pop()

    def release(self, slot: int) -> None:
        with self._lock:
            self._free.append(int(slot))

    def read_fabric(self, owner: str, meta: dict, stream) -> int:
        """Queues a copy of ``owner``'s word (``meta``: its read_epoch) into a scratch slot on ``stream`` (the backend's
        own when None), behind what the stream holds; the slot (the caller records the event after it)."""
        fab = (meta.get("epoch_registration") or {}).get("fabric")
        if not fab:
            raise RuntimeError(f"{owner} exports no FABRIC epoch segment")
        be = self.be
        key = (str(owner), bytes(meta["source_process"]))
        ph = self._imports.get(key)
        if ph is None:
            ph = self._imports[key] = PeerHost(bytes(fab["blob"]), int(fab["size"]), be.device, be.cu)
        slot = self._slot()
        try:
            be.copier.copy_ranges(np.asarray([self._scratch.base + 8 * slot], np.int64),
                                  np.asarray([ph.base + int(fab["offset"])], np.int64), np.asarray([8], np.int64),
                                  be.stream if stream is None else int(stream))
        except Exception:
            self.release(slot)
            raise
        return slot

    def read_nic(self, owner: str, meta: dict):
        """Posts a one-sided READ of ``owner``'s word into a scratch slot over this process's NIC agent: (slot,
        handle; the backend's ``nic_state`` polls it)."""
        be = self.be
        regs = (meta.get("epoch_registration") or {}).get("nic") or []
        if be.nic is None or not regs:
            raise RuntimeError(f"no NIC path to the export epoch of {owner}")
        peer = be.nic.connect(f"epoch:{owner}", bytes(regs[0]["meta"]))
        slot = self._slot()
        try:
            h = be.nic.post("READ", (np.asarray([self._scratch.base + 8 * slot], np.int64), np.asarray([8], np.int64)),
                            "DRAM", 0, np.asarray([int(meta["epoch_address"])], np.int64), "DRAM", peer)
        except Exception:
            self.release(slot)
            raise
        return slot, h

    def value(self, slot: int) -> int:
        return int(build_lib().atrium_epoch_read(self._scratch.base + 8 * int(slot)))
