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
"""The host arena (spec 2.4, M1 item 2): this machine's host memory for the pool, behind one interface. Mapping only:
the free lists live in the directory.

An arena is allocated once at start-up by this machine's mover process: per NUMA node a run of `segment_bytes`
(`SEGMENT_BYTES`, 16 GiB) segments, cut into `protocol.GRAIN_BYTES` (0.5 MiB) grains. A grain run is
`protocol.Grains(machine, numa, segment, offset, count)`; `HostArena.address(grains)` is where it is in THIS process.
A run never crosses a segment (segments are separate allocations).

Backends (`create_arena`, chosen by `settings().arena` = TRTLLM_KV_POOL_ARENA):
- `cumem` (`CuMemArena`, the default; option 2): one cuMemCreate(location HOST_NUMA, handles FABRIC + POSIX FD) per
  segment, all segments of a node mapped back to back in one VA reservation, CPU access granted with
  cuMemSetAccess(HOST_NUMA). The mover makes it without any CUDA context (none is needed, so it takes no
  GPU memory). Engines of this machine import it by POSIX FD (the mover sends the FDs over its UNIX socket,
  SCM_RIGHTS, see mover.py); engines of other machines import the FABRIC handles (remote.py) and copy straight from /
  to it with their copy engines over NVLink. Each segment names a forwarding card (`forward_device`), the node's GPUs
  in turn (spec 2.5: the export spread over the 4 cards): the token buckets' key; which GPU really forwards other
  machines' traffic is the fabric's choice. If the driver refuses FABRIC + POSIX FD together, the
  segments carry FABRIC only and this machine's engines import that (`posix_fd` False in the export).
- `anon` (`AnonArena`; option 3, the fallback): private anonymous memory of the mover:
  NUMA preferred before the first touch, huge pages where the kernel gives them,
  excluded from children, pre-faulted, mlocked. Pinned private pages are skipped by compaction at their first check.
  Not reachable by any copy engine of another process: same-machine processes read and write it with
  process_vm_readv / writev (`import_export` returns a `ProcessArenaView`); other machines only over a network card
  (not in M1).
- `mooncake` (`MooncakeArena`): Mooncake used only as the host allocator, through its public Python API, unmodified:
  each segment is one `mooncake.engine.TransferEngine.allocate_managed_buffer` (malloc + registration with Mooncake's
  transport, so other machines can reach it with the transfer engine's reads and writes), allocated on a thread that
  prefers the segment's NUMA node. No master, no store objects: Mooncake's store allocates objects itself, which
  cannot sit behind an arena whose free lists are the directory's. Same-machine access as `anon`. MC_MAX_MR_SIZE is
  held at <= 2 GiB (registrations past 2^32 bytes wrapped).
Shared-memory files (option 1) are not offered: pinned shared pages kept kcompactd
busy at ~100 %.

Start-up `selftest()` writes patterns at the byte offsets 2^32, 2^33 and 2^34 of every node's arena (a window around
each), reads them back by CPU, reads and writes them by copy engine, and checks that nothing landed at the offset
modulo 2^32 (the wrap). The mover runs the CPU half; the copy-engine half needs a CUDA context,
so an engine that imports the arena with a device and CPU access runs it.

CUDA (cuda.bindings.driver) and Mooncake are imported lazily, inside the backends that need them: this module imports
on a CPU-only machine and in the mover process, which loads this package by path without importing tensorrt_llm.
Tests stand in for `CuMemDriver` and for the Mooncake transfer engine.
"""

import abc
import contextlib
import ctypes
import errno
import math
import mmap
import os
import platform
import re
import resource
import socket
import sys
import threading
import time
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .protocol import GRAIN_BYTES, Grains

__all__ = [
    "AnonArena",
    "ArenaError",
    "CuMemArena",
    "CuMemDeviceArena",
    "DEVICE_LOCATION_BASE",
    "CuMemDriver",
    "HostArena",
    "MooncakeArena",
    "ProcessArenaView",
    "SEGMENT_BYTES",
    "SELFTEST_OFFSETS",
    "allocate_slice",
    "allow_readers",
    "clip_pieces",
    "create_arena",
    "create_device_arena",
    "device_location",
    "import_export",
    "is_device_location",
    "numa_prefer_range",
    "location_device",
    "node_cpus",
    "pair_pieces",
    "plan_device_bytes",
]

SEGMENT_BYTES = 16 << 30
#: A cuMem node whose creates still run out of memory after its reclaim passes keeps the segments it has if they are at
#: least this share of what it was asked (the arena is reported shrunk), and refuses below it.
SHRINK_FLOOR = 0.75
#: A cuMemCreate of a host segment over this many seconds is a stall (create_stats; the smoke judges none).
CREATE_SLOW_S = 1.0
#: numa_reclaim: what a node keeps free beyond the arena it is about to make (kernel watermarks, other users), the
#: size of the anonymous chunks it faults, and what of the node's free + clean page cache it never takes.
RECLAIM_MARGIN_BYTES = 2 << 30
RECLAIM_CHUNK_BYTES = 1 << 30
RECLAIM_SAFETY_BYTES = 1 << 30
#: The fit pass's modes (TRTLLM_KV_POOL_ARENA_FIT_PASS_MODE; unset: as before). Under MPOL_PREFERRED_MANY a fault
#: never reclaims: below its node's min watermark it takes another node's page (alloc_pages_preferred_many's second
#: pass), so the node's page cache goes only as fast as kswapd frees it (measured: 7-8 GiB/s against the pass's
#: 25-30 GiB/s, 10-22% of the pass landed on the other node and 45-67 GiB of cache stayed). "prefer": every chunk
#: preferred (TRTLLM_KV_POOL_ARENA_FIT_PASS_PREFER's); "paced": preferred, each chunk waiting for kswapd while the
#: node is near its low watermark; "bind": MPOL_BIND, so the fault reclaims the node's page cache itself as Mooncake's
#: donor and other host pools do, each chunk only while the node's MemFree plus what it can reclaim stays at its
#: floor or its high watermark (boost included) above it.
PASS_MODES = ("prefer", "paced", "bind")
#: paced: a chunk waits while the node's MemFree less the chunk is below its low watermark (boost included) plus this,
#: polling every PACE_POLL_S, until the node gave no free memory nor page cache back for PACE_STALL_S or it waited
#: PACE_MAX_S in all; then it goes on (that chunk may land elsewhere).
PACE_MARGIN_BYTES = 2 << 30
PACE_POLL_S = 0.05
PACE_STALL_S = 1.0
PACE_MAX_S = 30.0
#: bind: a chunk slower than this (the node's direct reclaim struggling) ends the binding: the rest is preferred.
BIND_SLOW_S = 2.0
#: The paced pass's bind top-up (CuMemArena.create `bind_topup`, with `fit` and pass mode "paced"; the mover's
#: TRTLLM_KV_POOL_ARENA_FIT_TOPUP, on with paced unless switched off). On an 11-node run, NUMA 1 of three nodes
#: came to the plan with ~150 GiB of stale page cache and paced reclaimed none of it -- under MPOL_PREFERRED_MANY a
#: fault the node is short for takes NUMA 0's page instead of reclaiming, NUMA 1 never reached its watermarks and its
#: kswapd was never woken -- so the fit asked 78-81% of the plan there. After paced, a side (NUMA node) whose room (the
#: fit's rule) is short of its plan and that still has TOPUP_MIN_RECLAIMABLE_BYTES of reclaimable page cache is
#: faulted with MPOL_BIND -- the fault reclaims the node itself, as Mooncake's donor and other host pools do -- in
#: TOPUP_CHUNK_BYTES chunks (numa_bind_topup), until it gained the shortfall (+ RECLAIM_MARGIN_BYTES), each chunk only
#: while MemFree + reclaimable - the chunk stays at max(floor, high watermark, boost included) or above, both re-read
#: before it; a chunk over TOPUP_SLOW_S gives the side up (nothing preferred after it).
TOPUP_CHUNK_BYTES = 1 << 30
TOPUP_MIN_RECLAIMABLE_BYTES = 8 << 30
TOPUP_SLOW_S = 2.0
#: Byte offsets of every node's arena the start-up selftest probes (a window around each).
SELFTEST_OFFSETS = (1 << 32, 1 << 33, 1 << 34)
SELFTEST_WINDOW = 64 << 10
#: A write that wrapped would land at its offset modulo this (registrations past 2^32 bytes).
SELFTEST_WRAP = 1 << 32
#: Largest Mooncake registration (one memory region); MC_MAX_MR_SIZE above it is refused.
MOONCAKE_MAX_MR_BYTES = 2 << 30

HANDLE_POSIX_FD = 0x1  # CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
HANDLE_FABRIC = 0x8  # CU_MEM_HANDLE_TYPE_FABRIC

_U64 = (1 << 64) - 1
CopyFn = Callable[[Sequence[int], Sequence[int], Sequence[int]], None]


class ArenaError(RuntimeError):
    """An arena that cannot be built, imported or addressed as asked; a selftest that failed."""


# ---------------------------------------------------------------------------------------------------------------
# the interface


class HostArena(abc.ABC):
    """One machine's host arena as this process sees it: segments per NUMA node, each `segment_bytes`.

    `owner`: this process allocated it (the mover). `cpu_access` / `device_access`: this process's CPU / copy engine
    may touch the bytes at `address()`. Thread-safe for addressing once built; `close()` only when no copy and no
    reader touches it any more.
    """

    kind = ""

    def __init__(
        self,
        machine: str,
        segment_bytes: int,
        *,
        owner: bool,
        cpu_access: bool,
        device_access: bool,
    ):
        if segment_bytes <= 0 or segment_bytes % GRAIN_BYTES:
            raise ArenaError(
                f"a segment of {segment_bytes} B is not a whole number of {GRAIN_BYTES} B grains"
            )
        self.machine = str(machine)
        self.segment_bytes = int(segment_bytes)
        self.owner = bool(owner)
        self.cpu_access = bool(cpu_access)
        self.device_access = bool(device_access)
        self._bases: Dict[int, List[int]] = {}
        self._forward: Dict[int, List[int]] = {}
        self._closed = False

    # ---- shape ----

    @property
    def grains_per_segment(self) -> int:
        return self.segment_bytes // GRAIN_BYTES

    @property
    def numa_nodes(self) -> Tuple[int, ...]:
        return tuple(sorted(self._bases))

    def segments(self, numa: int) -> int:
        return len(self._bases.get(int(numa), ()))

    def nbytes(self, numa: Optional[int] = None) -> int:
        nodes = self.numa_nodes if numa is None else (int(numa),)
        return sum(self.segments(n) for n in nodes) * self.segment_bytes

    def forward_device(self, numa: int, segment: int) -> int:
        """The GPU of this machine the segment is exported through (its forwarding card), -1 if none."""
        row = self._forward.get(int(numa), [])
        return row[int(segment)] if 0 <= int(segment) < len(row) else -1

    # ---- addressing ----

    def _resolve(self, g: Grains) -> int:
        if self._closed:
            raise ArenaError(f"arena of {self.machine} is closed")
        if g.machine != self.machine:
            raise ArenaError(f"grains of {g.machine} asked of the arena of {self.machine}")
        bases = self._bases.get(int(g.numa))
        if bases is None:
            raise ArenaError(f"{self.machine} has no arena on NUMA node {g.numa}")
        if not 0 <= g.segment < len(bases):
            raise ArenaError(
                f"{self.machine} NUMA {g.numa} has {len(bases)} segments, not {g.segment + 1}"
            )
        if g.count <= 0 or g.offset < 0 or g.offset + g.count > self.grains_per_segment:
            raise ArenaError(
                f"grains [{g.offset}, {g.offset + g.count}) outside a segment of "
                f"{self.grains_per_segment}"
            )
        return bases[g.segment] + g.offset * GRAIN_BYTES

    def address(self, grains: Grains) -> int:
        """Where the run is in this process (CPU and / or this process's copy engine, see the access flags)."""
        if not (self.cpu_access or self.device_access):
            raise ArenaError(
                f"the {self.kind} arena of {self.machine} is not mapped in this process"
            )
        return self._resolve(grains)

    def spans(self, runs: Sequence[Grains]) -> List[Tuple[int, int]]:
        """(address, bytes) of each run, in order (one page may take several runs)."""
        return [(self.address(g), g.count * GRAIN_BYTES) for g in runs]

    def base(self, numa: int, segment: int) -> int:
        return self.address(Grains(self.machine, int(numa), int(segment), 0, 1))

    def view(self, grains: Grains) -> memoryview:
        """The run's bytes, for this process's CPU (no copy)."""
        if not self.cpu_access:
            raise ArenaError(
                f"the {self.kind} arena of {self.machine} has no CPU access in this process"
            )
        address, nbytes = self._resolve(grains), grains.count * GRAIN_BYTES
        return memoryview((ctypes.c_ubyte * nbytes).from_address(address)).cast("B")

    # ---- lifecycle ----

    @abc.abstractmethod
    def export(self) -> dict:
        """What other processes need to reach this arena (JSON-able except POSIX FDs, which are ints valid here)."""

    def close(self) -> None:
        self._closed = True
        self._bases = {}

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "machine": self.machine,
            "owner": self.owner,
            "cpu": self.cpu_access,
            "device": self.device_access,
            "segment_bytes": self.segment_bytes,
            "segments": {n: self.segments(n) for n in self.numa_nodes},
            "gib": self.nbytes() / (1 << 30),
        }

    # ---- the start-up selftest ----

    def _pieces(self, numa: int, start: int, nbytes: int) -> List[Tuple[int, int]]:
        """(address, bytes) of [start, start + nbytes) of NUMA `numa`'s arena, split at segment ends."""
        out = []
        end = start + nbytes
        while start < end:
            seg, off = divmod(start, self.segment_bytes)
            n = min(end - start, self.segment_bytes - off)
            out.append((self._resolve(Grains(self.machine, numa, seg, 0, 1)) + off, n))
            start += n
        return out

    def _cpu_write(self, numa: int, start: int, data: np.ndarray) -> None:
        done = 0
        src = int(data.ctypes.data)
        for address, n in self._pieces(numa, start, data.nbytes):
            ctypes.memmove(address, src + done, n)
            done += n

    def _cpu_read(self, numa: int, start: int, nbytes: int) -> bytes:
        return b"".join(
            ctypes.string_at(address, n) for address, n in self._pieces(numa, start, nbytes)
        )

    def selftest_copier(self) -> Tuple[Optional[CopyFn], int]:
        """(synchronous copy function of this process's copy engine, device scratch address) for `selftest`, or
        (None, 0) when this backend has none."""
        return None, 0

    def selftest(
        self,
        copy: Optional[CopyFn] = None,
        scratch: int = 0,
        *,
        offsets: Sequence[int] = SELFTEST_OFFSETS,
        window: int = SELFTEST_WINDOW,
        wrap: int = SELFTEST_WRAP,
        strict: bool = True,
    ) -> dict:
        """Probe every node's arena around each of `offsets` (a `window`-byte window centred on it):

        1. the CPU writes pattern A into the window and reads it back;
        2. with `copy` (a synchronous copy-engine copy; default: `selftest_copier()`): copies the window into a check
           area of the arena (through `scratch`, a device buffer of `window` bytes, when given) and the CPU compares
           it with A -- the copy engine READ at the offset;
        3. the CPU writes pattern B into the check area and pattern Q into the window's image modulo `wrap`; the
           copy engine copies B into the window; the CPU finds B there and Q untouched -- the copy engine WROTE at the
           offset, and nothing wrapped.
        Probes past a node's arena are listed as skipped. Returns {"ok", "probes", "skipped"}; `strict` raises
        ArenaError when a probe failed."""
        if not self.cpu_access:
            raise ArenaError("the selftest needs CPU access to the arena in this process")
        if copy is None:
            copy, scratch = self.selftest_copier()
        if window <= 0 or window % 16 or window > self.segment_bytes:
            raise ArenaError(f"selftest window {window} B: a multiple of 16 up to one segment")
        report = {"ok": True, "probes": [], "skipped": [], "copy_engine": copy is not None}
        for numa in self.numa_nodes:
            size = self.nbytes(numa)
            for p in offsets:
                lo, hi = int(p) - window // 2, int(p) + window // 2
                if lo < 0 or hi > size:
                    report["skipped"].append(
                        {"numa": numa, "offset": int(p), "why": f"arena of {size} B"}
                    )
                    continue
                probe = self._probe(numa, lo, window, int(p), copy, scratch, int(wrap), size)
                report["probes"].append(probe)
                report["ok"] = report["ok"] and all(v is not False for v in probe.values())
        if strict and not report["ok"]:
            raise ArenaError(f"host arena selftest failed on {self.machine}: {report['probes']}")
        return report

    def _probe(
        self,
        numa: int,
        lo: int,
        window: int,
        p: int,
        copy: Optional[CopyFn],
        scratch: int,
        wrap: int,
        size: int,
    ) -> dict:
        probe = {
            "numa": numa,
            "offset": p,
            "cpu": False,
            "copy_read": None,
            "copy_write": None,
            "wrap": None,
        }
        images = _wrapped_images(lo, window, wrap)
        check = _free_slot(size, window, [(lo, window)] + images)
        if check is None:
            raise ArenaError(
                f"NUMA {numa}: no room for the selftest's check area beside offset {p}"
            )
        a, b = _pattern(_seed(numa, p, 1), window), _pattern(_seed(numa, p, 2), window)
        self._cpu_write(numa, lo, a)
        probe["cpu"] = self._cpu_read(numa, lo, window) == a.tobytes()
        if copy is not None:
            for start, n in images:  # a read that wrapped would return these bytes instead of A
                self._cpu_write(numa, start, _pattern(_seed(numa, p, 3) + start, n))
            self._copy_through(
                copy, scratch, self._pieces(numa, check, window), self._pieces(numa, lo, window)
            )
            probe["copy_read"] = self._cpu_read(numa, check, window) == a.tobytes()
            self._cpu_write(numa, check, b)
            before = [self._cpu_read(numa, start, n) for start, n in images]
            self._copy_through(
                copy, scratch, self._pieces(numa, lo, window), self._pieces(numa, check, window)
            )
            probe["copy_write"] = self._cpu_read(numa, lo, window) == b.tobytes()
            probe["wrap"] = before == [self._cpu_read(numa, start, n) for start, n in images]
        zeros = np.zeros(window, dtype=np.uint8)
        self._cpu_write(numa, lo, zeros)
        self._cpu_write(numa, check, zeros)
        for start, n in images:
            self._cpu_write(numa, start, zeros[:n])
        return probe

    @staticmethod
    def _copy_through(
        copy: CopyFn, scratch: int, dst: List[Tuple[int, int]], src: List[Tuple[int, int]]
    ) -> None:
        if scratch:
            nbytes = sum(n for _, n in src)
            copy(*pair_pieces([(int(scratch), nbytes)], src))
            copy(*pair_pieces(dst, [(int(scratch), nbytes)]))
        else:
            copy(*pair_pieces(dst, src))


def _pattern(seed: int, nbytes: int) -> np.ndarray:
    words = (np.arange(-(-nbytes // 8), dtype=np.uint64) + np.uint64(seed & _U64)) * np.uint64(
        0x9E3779B97F4A7C15
    )
    words ^= words >> np.uint64(29)
    return words.view(np.uint8)[:nbytes].copy()


def _seed(numa: int, offset: int, which: int) -> int:
    return (int(numa) * 0x100000001B3 + int(offset) * 0x9E3779B1 + which * 0x85EBCA77) & _U64


def _wrapped_images(start: int, nbytes: int, wrap: int) -> List[Tuple[int, int]]:
    """Where the bytes of [start, start + nbytes) at or past `wrap` would land modulo `wrap`, outside the range."""
    out = []
    pos, end = start, start + nbytes
    while pos < end:
        step = min(end, (pos // wrap + 1) * wrap) - pos
        if pos >= wrap:
            image = pos % wrap
            lo, hi = max(image, start), min(image + step, end)
            if lo >= hi:
                out.append((image, step))
            else:  # the part of the image inside the probed range itself cannot hold a sentinel
                out += [(s, e - s) for s, e in ((image, lo), (hi, image + step)) if e > s]
        pos += step
    return out


def _free_slot(size: int, nbytes: int, taken: Sequence[Tuple[int, int]]) -> Optional[int]:
    """The first `nbytes`-aligned offset where `nbytes` fit in [0, size) clear of every (start, length) of `taken`."""
    for start in range(0, size - nbytes + 1, nbytes):
        if all(start + nbytes <= s or s + n <= start for s, n in taken):
            return start
    return None


def clip_pieces(pieces: Sequence[Tuple[int, int]], nbytes: int) -> List[Tuple[int, int]]:
    """The (address, bytes) pieces holding the first `nbytes` bytes of the concatenation of `pieces`."""
    out, left = [], int(nbytes)
    for address, n in pieces:
        if left <= 0:
            break
        out.append((int(address), min(int(n), left)))
        left -= out[-1][1]
    if left > 0:
        raise ArenaError(f"{sum(n for _, n in pieces)} B of pieces hold less than {nbytes} B")
    return out


def pair_pieces(dst: Sequence[Tuple[int, int]], src: Sequence[Tuple[int, int]]):
    """(dsts, srcs, sizes) copying the concatenation of `src` pieces onto the concatenation of `dst` pieces (equal
    totals), split wherever a piece of either side ends."""
    dsts, srcs, sizes = [], [], []
    i = j = 0
    da, dn = dst[0]
    sa, sn = src[0]
    while True:
        n = min(dn, sn)
        dsts.append(da)
        srcs.append(sa)
        sizes.append(n)
        da, dn, sa, sn = da + n, dn - n, sa + n, sn - n
        if dn == 0:
            i += 1
            if i == len(dst):
                break
            da, dn = dst[i]
        if sn == 0:
            j += 1
            if j == len(src):
                break
            sa, sn = src[j]
    return dsts, srcs, sizes


# ---------------------------------------------------------------------------------------------------------------
# cuMem host-NUMA allocations (option 2, the default)


class CuMemDriver:
    """The CUDA driver calls of the cuMem arena, through cuda-python (imported here, lazily). Tests stand in for it.

    The calls and their order are the driver probes': cuMemCreate
    of a PINNED allocation at a HOST_NUMA location, cuMemExportToShareableHandle per handle type,
    cuMemImportFromShareableHandle, cuMemAddressReserve / cuMemMap / cuMemSetAccess. Every call runs in the context of
    the device last given to `use` (its primary context)."""

    def __init__(self):
        try:
            from cuda.bindings import driver as cu
        except ImportError:  # older cuda-python
            from cuda import cuda as cu
        self.cu = cu
        self._ck(cu.cuInit(0), "cuInit")
        self._contexts: Dict[int, object] = {}
        self._streams: Dict[int, object] = {}
        self._device: Optional[int] = None

    def _ck(self, ret, what: str):
        cu = self.cu
        err, values = (ret[0], ret[1:]) if isinstance(ret, tuple) else (ret, ())
        if err != cu.CUresult.CUDA_SUCCESS:
            try:
                name = cu.cuGetErrorName(err)[1]
                name = name.decode() if isinstance(name, bytes) else str(name)
            except Exception:  # noqa: BLE001
                name = str(err)
            raise ArenaError(f"{what} failed: {name}")
        if not values:
            return None
        return values[0] if len(values) == 1 else values

    def reclaim(
        self,
        numa: int,
        nbytes: int,
        by_contiguous: bool = False,
        floor: Optional[int] = None,
        prefer: bool = False,
        mode: Optional[str] = None,
    ) -> dict:
        """Before cuMemCreate(HOST_NUMA) asks node `numa` for `nbytes`: reclaim_node (the stand-ins record it).
        `floor`: numa_reclaim's (the node's MemFree its faults never go below); `mode`: its PASS_MODES."""
        return reclaim_node(
            numa, nbytes, by_contiguous=by_contiguous, floor=floor, prefer=prefer, mode=mode
        )

    def bind_topup(self, numa: int, need: int, floor: int) -> dict:
        """The paced pass's bind top-up on node `numa` (create's `bind_topup`): numa_bind_topup."""
        return numa_bind_topup(numa, need, floor=floor)

    def node_free(self, numa: int) -> Optional[int]:
        """NUMA node `numa`'s MemFree now, bytes (None if unreadable): a floored create's check (CuMemArena.create)."""
        return node_meminfo(numa).get("MemFree")

    def node_contiguous(self, numa: int) -> Optional[int]:
        """NUMA node `numa`'s free memory in blocks of 2 MiB and more now (/proc/buddyinfo, node_buddy), bytes (None if
        unreadable): create's `fit`."""
        return node_buddy(numa).get("free_2m_bytes")

    def compact(self, numa: int) -> dict:
        """The node's compaction at the start (create's `fit`): compact_node (root's; {skipped: why} if refused)."""
        return compact_node(numa)

    def thp_compact(self, numa: int, nbytes: int, floor: Optional[int]) -> dict:
        """create's `thp_compact`: thp_compact_node."""
        return thp_compact_node(numa, nbytes, floor)

    def node_watermarks(self, numa: int) -> Dict[str, Dict[str, int]]:
        """NUMA node `numa`'s zones' watermarks now (zone_watermarks), bytes: create's `fit` says them."""
        return zone_watermarks(numa)

    def node_reclaimable(self, numa: int) -> Optional[int]:
        """NUMA node `numa`'s page cache the kernel can reclaim without writing or unmapping (node_reclaimable)."""
        return node_reclaimable(node_meminfo(numa))

    def use(self, device: int) -> None:
        """Make `device`'s primary context current on the calling thread (retained once per process)."""
        cu = self.cu
        if int(device) not in self._contexts:
            dev = self._ck(cu.cuDeviceGet(int(device)), "cuDeviceGet")
            self._contexts[int(device)] = self._ck(
                cu.cuDevicePrimaryCtxRetain(dev), "cuDevicePrimaryCtxRetain"
            )
        self._ck(cu.cuCtxSetCurrent(self._contexts[int(device)]), "cuCtxSetCurrent")
        self._device = int(device)

    def _prop(self, numa: int, handle_types: int, device: Optional[int] = None):
        """A PINNED allocation on host NUMA node `numa`, or with `device` on that GPU's memory."""
        cu = self.cu
        prop = cu.CUmemAllocationProp()
        prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        location = cu.CUmemLocation()
        if device is None:
            location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
            location.id = int(numa)
        else:
            location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            location.id = int(device)
        prop.location = location
        try:
            prop.requestedHandleTypes = int(handle_types)
        except Exception:  # noqa: BLE001 - an enum-typed field: the combined value through the enum
            prop.requestedHandleTypes = cu.CUmemAllocationHandleType(int(handle_types))
        return prop

    def granularity(self, numa: int, handle_types: int, device: Optional[int] = None) -> int:
        flag = self.cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
        return int(
            self._ck(
                self.cu.cuMemGetAllocationGranularity(self._prop(numa, handle_types, device), flag),
                "cuMemGetAllocationGranularity",
            )
        )

    def create(self, size: int, numa: int, handle_types: int, device: Optional[int] = None) -> int:
        where = f"HOST_NUMA {numa}" if device is None else f"DEVICE {device}"
        return int(
            self._ck(
                self.cu.cuMemCreate(int(size), self._prop(numa, handle_types, device), 0),
                f"cuMemCreate({where}, handles {handle_types:#x})",
            )
        )

    def mem_info(self) -> Tuple[int, int]:
        """(free, total) bytes of the current context's device (cuMemGetInfo)."""
        free, total = self._ck(self.cu.cuMemGetInfo(), "cuMemGetInfo")
        return int(free), int(total)

    def current_device(self) -> Optional[int]:
        """The device of the calling thread's current context (an engine's GPU), None without a context."""
        ctx = self._ck(self.cu.cuCtxGetCurrent(), "cuCtxGetCurrent")
        if ctx is None or not int(ctx):
            return None
        return int(self._ck(self.cu.cuCtxGetDevice(), "cuCtxGetDevice"))

    def host_numa(self, device: int) -> int:
        """The host NUMA node of `device` (CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID), whatever CUDA_VISIBLE_DEVICES says."""
        cu = self.cu
        dev = self._ck(cu.cuDeviceGet(int(device)), "cuDeviceGet")
        return int(
            self._ck(
                cu.cuDeviceGetAttribute(
                    cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, dev
                ),
                "cuDeviceGetAttribute(HOST_NUMA_ID)",
            )
        )

    def bus_id(self, device: int) -> str:
        """The PCI bus id of `device` (cuDeviceGetPCIBusId), lower case: one name per GPU across processes."""
        dev = self._ck(self.cu.cuDeviceGet(int(device)), "cuDeviceGet")
        raw = self._ck(self.cu.cuDeviceGetPCIBusId(32, dev), "cuDeviceGetPCIBusId")
        return (
            (raw.decode() if isinstance(raw, bytes) else str(raw)).split("\x00")[0].strip().lower()
        )

    def reserve(self, size: int, align: int) -> int:
        return int(
            self._ck(
                self.cu.cuMemAddressReserve(int(size), int(align), 0, 0), "cuMemAddressReserve"
            )
        )

    def free_va(self, va: int, size: int) -> None:
        self._ck(
            self.cu.cuMemAddressFree(self.cu.CUdeviceptr(int(va)), int(size)), "cuMemAddressFree"
        )

    def map(self, va: int, size: int, handle: int) -> None:
        self._ck(self.cu.cuMemMap(int(va), int(size), 0, int(handle), 0), "cuMemMap")

    def unmap(self, va: int, size: int) -> None:
        self._ck(self.cu.cuMemUnmap(int(va), int(size)), "cuMemUnmap")

    def release(self, handle: int) -> None:
        self._ck(self.cu.cuMemRelease(int(handle)), "cuMemRelease")

    def set_access(
        self, va: int, size: int, devices: Sequence[int], host_numa: Optional[int]
    ) -> None:
        """Read-write access for each device and, with `host_numa`, for the CPU: one call when the driver takes the
        devices and the HOST_NUMA location together; else the devices alone, then the CPU alone (HOST_NUMA, or HOST
        if the driver refuses that). Probes set device access in the engines and HOST_NUMA access in the mover, never
        both in one call."""
        cu = self.cu
        types = cu.CUmemLocationType

        def desc(kind, ident):
            location = cu.CUmemLocation()
            location.type = kind
            location.id = int(ident)
            d = cu.CUmemAccessDesc()
            d.location = location
            d.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            return d

        def call(descs, what):
            self._ck(cu.cuMemSetAccess(int(va), int(size), descs, len(descs)), what)

        gpus = [desc(types.CU_MEM_LOCATION_TYPE_DEVICE, d) for d in devices]
        if host_numa is None:
            call(gpus, "cuMemSetAccess(devices)")
            return
        numa = desc(types.CU_MEM_LOCATION_TYPE_HOST_NUMA, host_numa)
        try:
            call(
                gpus + [numa],
                "cuMemSetAccess(devices + HOST_NUMA)" if gpus else "cuMemSetAccess(HOST_NUMA)",
            )
            return
        except ArenaError as exc:
            first = exc
        if gpus:
            call(gpus, "cuMemSetAccess(devices)")
            try:
                call([numa], "cuMemSetAccess(HOST_NUMA)")
                return
            except ArenaError as exc:
                first = exc
        try:
            call([desc(types.CU_MEM_LOCATION_TYPE_HOST, 0)], "cuMemSetAccess(HOST)")
        except ArenaError as last:
            raise ArenaError(f"CPU access refused: {first}; {last}") from last

    def export(self, handle: int, kind: str):
        """FABRIC handle bytes, or a POSIX file descriptor (int, valid in this process)."""
        cu = self.cu
        if kind == "fabric":
            blob = self._ck(
                cu.cuMemExportToShareableHandle(
                    int(handle), cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC, 0
                ),
                "cuMemExportToShareableHandle(FABRIC)",
            )
            return bytes(blob.data) if hasattr(blob, "data") else bytes(blob)
        return int(
            self._ck(
                cu.cuMemExportToShareableHandle(
                    int(handle),
                    cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                    0,
                ),
                "cuMemExportToShareableHandle(POSIX_FD)",
            )
        )

    def import_handle(self, value, kind: str) -> int:
        cu = self.cu
        if kind == "fabric":
            return int(
                self._ck(
                    cu.cuMemImportFromShareableHandle(
                        bytes(value), cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
                    ),
                    "cuMemImportFromShareableHandle(FABRIC)",
                )
            )
        return int(
            self._ck(
                cu.cuMemImportFromShareableHandle(
                    int(value),
                    cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                ),
                "cuMemImportFromShareableHandle(POSIX_FD)",
            )
        )

    def copy_sync(self, dsts: Sequence[int], srcs: Sequence[int], sizes: Sequence[int]) -> None:
        """Copy-engine copies on a stream of the current device, then wait for them."""
        cu = self.cu
        device = -1 if self._device is None else self._device
        if device not in self._streams:
            self._streams[device] = self._ck(cu.cuStreamCreate(1), "cuStreamCreate")
        stream = self._streams[device]
        for dst, src, n in zip(dsts, srcs, sizes):
            self._ck(cu.cuMemcpyAsync(int(dst), int(src), int(n), stream), "cuMemcpyAsync")
        self._ck(cu.cuStreamSynchronize(stream), "cuStreamSynchronize")

    def device_alloc(self, size: int) -> int:
        return int(self._ck(self.cu.cuMemAlloc(int(size)), "cuMemAlloc"))

    def device_free(self, address: int) -> None:
        self._ck(self.cu.cuMemFree(int(address)), "cuMemFree")


class CuMemArena(HostArena):
    """Option 2: cuMem host-NUMA allocations, FABRIC + POSIX FD exportable (see the module doc)."""

    kind = "cumem"

    def __init__(
        self,
        machine: str,
        segment_bytes: int,
        driver,
        *,
        owner: bool,
        cpu_access: bool,
        device_access: bool,
        devices: Sequence[int] = (),
    ):
        super().__init__(
            machine, segment_bytes, owner=owner, cpu_access=cpu_access, device_access=device_access
        )
        self._driver = driver
        self.devices = [int(d) for d in devices]
        self.align = 0
        self.posix_fd = False
        self.import_handle_kind = ""
        self._handles: List[int] = []
        self._maps: List[Tuple[int, int]] = []  # (va, size) mapped
        self._vas: List[Tuple[int, int]] = []  # (va, size) reserved
        self._exports: Dict[
            int, List[dict]
        ] = {}  # owner: per node, per segment {"fabric": hex, "fd": int}
        self._scratch = 0
        self.context_device: Optional[int] = (
            None  # owner: the GPU whose context a driver wanted, if any
        )
        #: per NUMA node: planned_bytes, created_bytes, created_share, shrunk, reclaim (its numa_reclaim passes)
        self.made: Dict[int, dict] = {}
        #: per NUMA node, with create's `bind_topup`: what its top-up did or why it did not run (_bind_topup)
        self.bind_topup: Dict[int, dict] = {}

    @classmethod
    def create(
        cls,
        machine: str,
        numa_bytes: Mapping[int, int],
        *,
        devices_by_numa: Mapping[int, Sequence[int]],
        segment_bytes: int = SEGMENT_BYTES,
        driver=None,
        cpu_access: bool = True,
        posix_fd: bool = True,
        device_access: bool = False,
        shrink_floor: float = SHRINK_FLOOR,
        on_event: Optional[Callable[..., None]] = None,
        floor_bytes: Optional[Mapping[int, int]] = None,
        fit: bool = False,
        thp_compact: bool = False,
        fit_room: str = "contiguous",
        wmark_margin: int = 4 << 30,
        wmark: str = "high",
        pass_prefer: bool = False,
        pass_mode: Optional[str] = None,
        bind_topup: bool = False,
    ) -> "CuMemArena":
        """Allocate `numa_bytes[n] // segment_bytes` segments on each node n and map them for this CPU (`cpu_access`)
        and, with `device_access`, for every GPU of `devices_by_numa`. A node's GPUs (`devices_by_numa[n]`) alternate
        as its segments' forwarding cards, the token buckets' keys.

        Before a node's creates the node is made able to give what it is asked (`driver.reclaim`, reclaim_node: page
        cache reclaimed, then the node compacted, each only when needed) -- cuMemCreate(HOST_NUMA) reclaims and
        compacts nothing (runs ran out of memory there with page cache, or with 85 GiB free but
        4.2 GiB of it in blocks of 2 MiB and more). A create that still runs out of memory gets one more pass for
        the rest of the node, sized by its contiguous shortfall -- page cache reclaimed for it too, `by_contiguous`
        --, and is tried again; one that runs out after that
        leaves the node with the segments it has if they are at least `shrink_floor` of the node's (reported in
        `made`, said on stderr: the arena is shrunk), and refuses the arena below that. Each out-of-memory is said
        with what the node looks like then (oom_facts: free memory, its blocks of 2 MiB and more, the cgroup,
        RLIMIT_MEMLOCK). Every
        node's outcome goes to `on_event(event, numa, made, count, exc)`: "first" (its first out-of-memory, before
        the second pass), "shrink" or "refuse", and "created" once its creates are over (exc None) -- the mover logs
        every node's memory and its engines' with it, so a node's creates eating into the next node show.

        `fit` (off by default; the mover's TRTLLM_KV_POOL_ARENA_FIT, after a run where NUMA 0's page cache, reclaimed,
        left 32-34 GiB free with 1.3-4.4 GiB of it in blocks of 2 MiB and more, its creates ran out at 352 of 356-368
        GiB, and the pass after that out-of-memory faulted the node until the OOM killer took its engines), with
        `floor_bytes` for every node -- each node's MemFree floor:
          1 every node's one reclaim pass (fault-in to its plan, then compaction, each only when needed; nothing
            faulted below the node's floor of free memory and clean cache) and one compaction (`driver.compact`: the
            kernel's compaction file, said where the container refuses it), all before the first create -- nothing is
            faulted once creates start
          2 the plan fitted to each node's room as it is then (fit_to_contiguous): its free memory in blocks of 2 MiB
            and more (/proc/buddyinfo, `driver.node_contiguous`) and its MemFree less its floor; a node short of its
            plan asks what it has, the rest is moved to the nodes with room left -- the total kept where it fits
            (`fit`: every node's numbers, said)
          3 each node's creates, its MemFree read before and after every segment (`driver.node_free`): a segment
            that would take it below its floor is not made, one after which it is below is given back at once; an
            out-of-memory gets no further pass -- the node keeps what it made ("arena shrink", said) and its missing
            segments are moved on to the next node (to the earlier ones, topped up without a pass, after the last);
            what no node could take is the arena's shortfall (`fit["short_segments"]`). Never refused.
        `thp_compact` (with `fit`; off by default): after its pass every node is also compacted by the kernel itself,
        no root needed -- anonymous memory bound to it, MADV_HUGEPAGE, faulted (thp_compact_node: each huge-page fault
        compacts the node for its block where THP's defrag allows) up to its plan, never below its floor, then
        unmapped -- before the fit reads its free blocks: its seconds and the node's free memory in blocks of 2 MiB and
        more before / after said.
        `fit_room` "available" (with `fit`; off: "contiguous"), because (the driver backs a host NUMA
        segment with 64 KiB pages -- 4 GiB segments made to the floor on a node with 44.4 GiB in blocks of 2 MiB and
        more, the kernel migrating 93 GiB for them -- and a run's NUMA 0 stopped at the boosted watermarks, its page
        cache gone): no reclaim pass at all; each node's room is its MemFree plus its reclaimable page cache
        (node_reclaimable) less its dynamic floor -- the larger of its floor and its zones' high watermarks (boost
        included) plus `wmark_margin` --, the free memory in blocks of 2 MiB and more left out; cuMemCreate's own
        allocations make the kernel reclaim and migrate. The checks before and after every segment read the same
        sum against the dynamic floor, the watermarks read again each time; `wmark` ("high", the default, "low" or
        "min") is the watermark the dynamic floor takes.
        `fit_room` "memfree" (with `fit`): the reclaim passes as "contiguous", then each node's room is its MemFree
        less its floor alone, its free memory in blocks of 2 MiB and more not asked for -- whether those 64 KiB pages
        serve cuMemCreate is what a bench decides (measured: 23-69 GiB of a short node's free memory was in smaller
        blocks after its pass).
        `pass_mode` (PASS_MODES, with `fit`; None: `pass_prefer` decides): the reclaim passes' (_fault_pass).
        `bind_topup` (with `fit`, pass mode "paced" and a pass -- not fit_room "available"; off by default): after
        every node's pass, each node still short of its plan by the fit's rule (fit_room_bytes) and with
        TOPUP_MIN_RECLAIMABLE_BYTES of reclaimable page cache gets an MPOL_BIND top-up for the shortfall
        (`driver.bind_topup`, numa_bind_topup), before the compaction and the fit; `bind_topup[n]` (and the fit's
        node rows) say what each node made / planned before and after it, what it faulted in how many chunks, and why
        it stopped or was not run.
        Without `fit`, `floor_bytes` alone floors the creates (checked before and after every segment, never refused
        there) and the passes (numa_reclaim `floor`) of the nodes it names; each node is made as ever, one by one.
        `made[n]` gets floor_bytes / floor_stop (where it stopped, MemFree, floor, short_bytes) for a floored node,
        and with `fit` its fit numbers, asked_segments, moved_in_segments, shrunk_segments.
        Without `device_access` -- the mover -- no CUDA context is made: a probe allocated, exported, mapped and
        opened CPU access with none, so the mover takes no GPU memory and the copy-engine half of the selftest runs in
        an engine that imports the arena with a device and CPU access. Should a driver refuse one of these calls
        without a context (CUDA_ERROR_INVALID_CONTEXT), the node's first GPU's primary context is made current once
        and the call repeated (`context_device`)."""
        if not (cpu_access or device_access):
            raise ArenaError("an arena mapped for neither this CPU nor a GPU")
        drv = driver if driver is not None else CuMemDriver()
        devices = sorted({int(d) for ds in devices_by_numa.values() for d in ds})
        arena = cls(
            machine,
            segment_bytes,
            drv,
            owner=True,
            cpu_access=cpu_access,
            device_access=device_access,
            devices=devices if device_access else (),
        )
        if fit_room not in ("contiguous", "available", "memfree"):
            raise ArenaError(f"fit_room {fit_room!r}: contiguous, available or memfree")
        if pass_mode is not None and pass_mode not in PASS_MODES:
            raise ArenaError(f"pass_mode {pass_mode!r}: one of {PASS_MODES}")
        if wmark not in ("min", "low", "high"):
            raise ArenaError(f"wmark {wmark!r}: min, low or high")
        arena._room, arena._wmark_margin, arena._wmark = (
            (fit_room if fit else "contiguous"),
            int(wmark_margin),
            wmark,
        )
        arena._pass_prefer = bool(
            pass_prefer
        )  # the floored passes' chunks preferred, the page cache counted
        arena._pass_mode = pass_mode  # PASS_MODES (None: `pass_prefer` decides)
        topup = bool(bind_topup) and fit and pass_mode == "paced" and fit_room != "available"  # nosec B105
        types = HANDLE_FABRIC | (HANDLE_POSIX_FD if posix_fd else 0)
        try:
            nodes = sorted((int(k), int(v)) for k, v in numa_bytes.items())
            counts, cards_of, floors = {}, {}, {}
            for numa, nbytes in nodes:
                counts[numa] = nbytes // segment_bytes
                cards_of[numa] = [int(d) for d in devices_by_numa.get(numa, ())]
                if counts[numa] <= 0:
                    raise ArenaError(
                        f"NUMA {numa}: {nbytes} B is less than one {segment_bytes} B segment"
                    )
                if not cards_of[numa]:
                    raise ArenaError(
                        f"NUMA {numa}: no GPU of this node to export its arena through"
                    )
                floors[numa] = (
                    None
                    if floor_bytes is None or numa not in floor_bytes
                    else int(floor_bytes[numa])
                )
            if fit and any(f is None for f in floors.values()):
                raise ArenaError(
                    f"fit needs every node's floor: floor_bytes {floor_bytes} for NUMA {sorted(counts)}"
                )
            passes: Dict[int, List[dict]] = {}
            asks = dict(counts)
            if fit:  # every node's pass and compaction before the first create: nothing faulted once creates start
                before = {numa: arena._node_room(numa) for numa in counts}
                for numa in counts:  # ("available": none -- the creates make the kernel reclaim)
                    passes[numa] = (
                        []
                        if fit_room == "available"
                        else [
                            arena._reclaim(numa, counts[numa] * segment_bytes, floor=floors[numa])
                        ]
                    )
                if topup:  # what paced left short, bound: the node's own page cache reclaimed
                    for numa in counts:
                        arena.bind_topup[numa] = arena._bind_topup(
                            numa, counts[numa] * segment_bytes, floors[numa]
                        )
                compacted = {numa: arena._compact(numa) for numa in counts}
                if thp_compact:
                    for numa in counts:
                        compacted[numa]["thp"] = arena._thp_compact(
                            numa, counts[numa] * segment_bytes, floors[numa]
                        )
                rooms = {n: arena._node_room(n) for n in counts}
                if (
                    fit_room == "memfree"
                ):  # after the pass, MemFree less the floor alone: cuMemCreate's 64 KiB pages
                    rooms = {n: dict(r, contiguous=None) for n, r in rooms.items()}
                fit_floors = dict(floors)
                if (
                    fit_room == "available"
                ):  # free blocks of 2 MiB and more + reclaimable cache - dynamic floor
                    fit_floors = {
                        n: arena._dyn_floor(n, floors[n], rooms[n].get("watermarks"))
                        for n in counts
                    }
                    rooms = {
                        n: dict(
                            r,
                            memfree=arena._available(r),
                            contiguous=None,
                            memfree_raw=r.get("memfree"),
                        )
                        for n, r in rooms.items()
                    }
                arena.fit = fit_to_contiguous(
                    counts,
                    segment_bytes,
                    fit_floors,
                    rooms,
                    passes=passes,
                    compacted=compacted,
                    before=before,
                )
                arena.fit["room"] = fit_room
                arena.fit["bind_topup"] = "bind" if topup else "off"
                for n, t in arena.bind_topup.items():
                    arena.fit["nodes"][n]["bind_topup"] = t
                if fit_room == "available":
                    for n in counts:
                        arena.fit["nodes"][n]["dyn_floor_bytes"] = fit_floors[n]
                arena._say_fit(arena.fit)
                asks = {n: arena.fit["nodes"][n]["ask_segments"] for n in counts}
            order = list(counts)
            carry = 0
            for i, numa in enumerate(order):
                ask, moved_in, carry = asks[numa] + carry, carry, 0
                if not fit:
                    passes[numa] = [arena._reclaim(numa, ask * segment_bytes, floor=floors[numa])]
                res = arena._make_node(
                    numa,
                    ask,
                    cards_of[numa],
                    types,
                    floors[numa],
                    passes[numa],
                    fit=fit,
                    shrink_floor=shrink_floor,
                    on_event=on_event,
                )
                types, made = res["types"], res["made"]
                arena.made[numa] = dict(
                    made_row(counts[numa] * segment_bytes, made * segment_bytes, passes[numa]),
                    oom_after_segments=res["oom_after"],
                    extra_pass=extra_pass_report(passes[numa], res["oom_after"], made),
                )
                if floors[numa] is not None:
                    arena.made[numa].update(floor_bytes=floors[numa], floor_stop=res["stop"])
                if fit:
                    arena.made[numa].update(
                        fit=arena.fit["nodes"][numa],
                        asked_segments=ask,
                        moved_in_segments=moved_in,
                        shrunk_segments=ask - made,
                    )
                    carry = ask - made
                    if carry:
                        later = order[i + 1] if i + 1 < len(order) else None
                        arena._say_shrink(numa, made, ask, res["stop"], later, earlier=order[:i])
                elif res["stop"] is not None:
                    arena._say_floor_stop(numa, res["stop"])
                if on_event is not None:
                    on_event("created", numa, made, ask, None)
            if (
                fit and carry
            ):  # the last node fell short: the earlier nodes take it, topped up without a pass
                for numa in sorted(
                    order[:-1],
                    key=lambda n: -(arena.fit["nodes"][n]["room_segments"] - arena.segments(n)),
                ):
                    up = arena.top_up(
                        numa, carry, cards=cards_of[numa], floor=floors[numa], reclaim=False
                    )
                    got = up["made_bytes"] // segment_bytes
                    row = arena.made[numa]
                    row["moved_in_segments"] += carry
                    row["created_bytes"] += got * segment_bytes
                    row["created_share"] = round(row["created_bytes"] / row["planned_bytes"], 4)
                    row["shrunk"] = row["created_bytes"] < row["planned_bytes"]
                    row["topped_up"] = {
                        "asked_segments": carry,
                        "made_segments": got,
                        "floor_stop": up["floor_stop"],
                    }
                    print(
                        f"[kv-pool arena] {machine}: arena fit: NUMA {numa} topped up with {got} of the {carry} "
                        "segments moved to it (no reclaim pass)",
                        file=sys.stderr,
                        flush=True,
                    )
                    carry -= got
                    if not carry:
                        break
            if fit:
                arena.fit["short_segments"] = carry
                arena.fit["made_segments"] = {n: arena.segments(n) for n in order}
                print(
                    f"[kv-pool arena] {machine}: arena fit: made {sum(arena.fit['made_segments'].values())} of the "
                    f"plan's {arena.fit['planned_segments']} segments ({arena.fit['made_segments']} per NUMA); short "
                    f"{carry} segments",
                    file=sys.stderr,
                    flush=True,
                )
            arena.posix_fd = all(
                r["fd"] is not None for rows in arena._exports.values() for r in rows
            )
        except BaseException:
            arena.close()
            raise
        return arena

    def _make_node(
        self,
        numa: int,
        count: int,
        cards: Sequence[int],
        types: int,
        floor: Optional[int],
        passes: List[dict],
        *,
        fit: bool,
        shrink_floor: float,
        on_event,
    ) -> dict:
        """`count` segments on NUMA node `numa` (create's step 3, or its node as ever without `fit`): reserved, made,
        exported, mapped, CPU / GPU access set. Floored: MemFree read before and after each segment. An out-of-memory:
        with `fit` the node keeps what it made, no further pass; without, one more pass for the rest and the segment
        again, then shrunk at `shrink_floor` or more of the node (floored: kept) or refused. Returns {made, stop,
        oom_after, types}."""
        drv, seg, machine = self._driver, self.segment_bytes, self.machine
        made, oom_after, stop = 0, None, None
        if count <= 0:
            return {"made": 0, "stop": None, "oom_after": None, "types": types}
        if self.device_access:
            drv.use(cards[0])
        types = self._granularity(numa, types, cards[0])
        va = self._call(cards[0], drv.reserve, count * seg, self.align)
        self._vas.append((va, count * seg))
        rows = self._exports.setdefault(numa, [])
        while made < count:
            stop = self._floor_stop(numa, floor, made, count, "before")
            if stop is not None:
                break
            if self.device_access:
                drv.use(cards[made % len(cards)])
            try:
                handle, types = self._create_segment(numa, types, cards[0])
            except ArenaError as exc:
                if "OUT_OF_MEMORY" not in str(exc):
                    raise
                if fit:  # no further pass once creates started: the node keeps what it made
                    oom_after = made
                    stop = self._floor_stop(
                        numa,
                        floor,
                        made,
                        count,
                        "out_of_memory",
                        said=f"{exc} after {made} of {count} segments; {oom_facts(numa)}",
                    )
                    if on_event is not None:
                        on_event("shrink", numa, made, count, exc)
                    break
                if (
                    len(passes) == 1
                ):  # one more pass for the rest of the node, then this segment again
                    oom_after = made
                    print(
                        f"[kv-pool arena] {machine}: NUMA {numa}: {exc} after {made} of {count} segments "
                        f"({made * seg / (1 << 30):.0f} GiB made; {oom_facts(numa)}): one more "
                        "reclaim pass for the rest of the node",
                        file=sys.stderr,
                        flush=True,
                    )
                    if on_event is not None:
                        on_event("first", numa, made, count, exc)
                    passes.append(
                        self._reclaim(numa, (count - made) * seg, by_contiguous=True, floor=floor)
                    )
                    continue
                said = (
                    f"{exc} after {made} of {count} segments; reclaim passes {passes_text(passes)}"
                )
                if floor is not None:  # a floored node keeps what it has: never refused
                    stop = self._floor_stop(numa, floor, made, count, "out_of_memory", said=said)
                    if on_event is not None:
                        on_event("shrink", numa, made, count, exc)
                    break
                short = made < math.ceil(shrink_floor * count - 1e-9)
                if on_event is not None:
                    on_event("refuse" if short else "shrink", numa, made, count, exc)
                if short:
                    raise ArenaError(
                        f"NUMA {numa}: {said}; {oom_facts(numa)}: below the "
                        f"{shrink_floor:.0%} a shrunk arena keeps"
                    ) from exc
                print(
                    f"[kv-pool arena] {machine}: WARNING: arena shrunk on NUMA {numa}: "
                    f"{made * seg / (1 << 30):.0f} of {count * seg / (1 << 30):.0f} "
                    f"GiB ({said})",
                    file=sys.stderr,
                    flush=True,
                )
                break
            rows.append(
                {
                    "fabric": self._call(cards[0], drv.export, handle, "fabric").hex(),
                    "fd": self._call(cards[0], drv.export, handle, "posix_fd")
                    if types & HANDLE_POSIX_FD
                    else None,
                }
            )
            self._call(cards[0], drv.map, va + made * seg, seg, handle)
            self._maps.append((va + made * seg, seg))
            made += 1
            stop = self._floor_stop(numa, floor, made, count, "after")
            if stop is not None:  # this segment took the node below its floor: given back at once
                self._give_back_last(cards[0], rows)
                made -= 1
                stop["given_back"] = 1
                break
        if made:
            if self.device_access:
                drv.use(cards[0])
            self._call(
                cards[0],
                drv.set_access,
                va,
                made * seg,
                self.devices if self.device_access else [],
                numa if self.cpu_access else None,
            )
            self._bases[numa] = [va + s * seg for s in range(made)]
            self._forward[numa] = [cards[s % len(cards)] for s in range(made)]
        else:  # a node that kept nothing (its reservation stays until close)
            self._exports.pop(numa, None)
        return {"made": made, "stop": stop, "oom_after": oom_after, "types": types}

    def _note_create(self, numa: int, seconds: float) -> None:
        row = self.__dict__.setdefault("_creates", {}).setdefault(
            int(numa), {"count": 0, "total_s": 0.0, "max_s": 0.0, "slow": 0}
        )
        row["count"] += 1
        row["total_s"] += seconds
        row["max_s"] = max(row["max_s"], seconds)
        row["slow"] += seconds > CREATE_SLOW_S

    def create_stats(self) -> Dict[int, dict]:
        """Every node's cuMemCreate calls so far: count, total and longest seconds, and how many took over
        CREATE_SLOW_S (an allocation stall the smoke counts)."""
        return {
            n: {
                "count": r["count"],
                "total_s": round(r["total_s"], 3),
                "max_s": round(r["max_s"], 3),
                "over_slow": int(r["slow"]),
                "slow_s": CREATE_SLOW_S,
            }
            for n, r in sorted(self.__dict__.get("_creates", {}).items())
        }

    def _node_room(self, numa: int) -> dict:
        """A node's room for fit_to_contiguous: MemFree, its free memory in blocks of 2 MiB and more, its zones'
        watermarks (None / {} unknown)."""
        read = getattr(self._driver, "node_contiguous", None)
        marks = getattr(self._driver, "node_watermarks", None)
        free_cache = getattr(self._driver, "node_reclaimable", None)
        return {
            "memfree": self._node_free(numa),
            "contiguous": None if read is None else read(int(numa)),
            "watermarks": {} if marks is None else marks(int(numa)),
            "reclaimable": None if free_cache is None else free_cache(int(numa)),
        }

    def _compact(self, numa: int) -> dict:
        """The node's one compaction at the start (`driver.compact`: compact_node); said where it was refused."""
        compact = getattr(self._driver, "compact", None)
        if compact is None:
            return {"skipped": "no compaction here"}
        out = compact(int(numa))
        if out.get("skipped"):
            print(
                f"[kv-pool arena] {self.machine}: compaction at the start on NUMA {numa}: not done "
                f"({out['skipped']}); going on",
                file=sys.stderr,
                flush=True,
            )
        return out

    def _thp_compact(self, numa: int, nbytes: int, floor: Optional[int]) -> dict:
        """The node's compaction by huge-page faults at the start (`driver.thp_compact`), said."""
        run = getattr(self._driver, "thp_compact", None)
        out = (
            {"skipped": "no THP compaction here"}
            if run is None
            else run(int(numa), int(nbytes), floor)
        )
        gib = lambda b: "?" if b is None else f"{b / (1 << 30):.1f}"  # noqa: E731
        if out.get("skipped"):
            text = f"not done ({out['skipped']})"
        else:
            text = (
                f"{gib(out.get('touched_bytes'))} GiB faulted as huge pages ({gib(out.get('huge_bytes'))} GiB of "
                f"them huge) in {out.get('s', 0):.1f} s; >= 2 MiB free {gib(out.get('contiguous_before'))} -> "
                f"{gib(out.get('contiguous_after'))} GiB; MemFree {gib(out.get('memfree_before'))} -> "
                f"{gib(out.get('memfree_after'))} GiB"
            )
            text += ", stopped at the floor" if out.get("floor_stop") else ""
        print(
            f"[kv-pool arena] {self.machine}: THP compaction at the start on NUMA {numa}: {text}",
            file=sys.stderr,
            flush=True,
        )
        return out

    def _say_fit(self, fit: Mapping) -> None:
        """One line a node ("arena fit: NUMA n: ..."): MemFree before and after its reclaim pass, its free memory in
        blocks of 2 MiB and more after it, its plan, what it asks, how much less than its plan, how much it takes
        for the others, its compaction; then the arena's total."""
        gib = lambda b: "?" if b is None else f"{b / (1 << 30):.1f}"  # noqa: E731
        seg = self.segment_bytes
        for n, r in sorted(fit["nodes"].items()):
            c = r.get("compaction") or {}
            marks = "; ".join(
                f"{when} "
                + ", ".join(
                    f"{z} min {gib(w.get('min'))} low {gib(w.get('low'))} high {gib(w.get('high'))}"
                    + (f" boost {gib(w['boost'])}" if w.get("boost") else "")
                    for z, w in sorted(r.get(key, {}).items())
                )
                for when, key in (("before", "watermarks_before"), ("after", "watermarks"))
                if r.get(key)
            )
            pas = (
                f"{gib(r['memfree_before_reclaim_bytes'])} -> {gib(r['memfree_after_reclaim_bytes'])} GiB over its "
                "reclaim pass"
                if r.get("memfree_before_reclaim_bytes") is not None
                else "no reclaim pass"
            )
            print(
                f"[kv-pool arena] {self.machine}: arena fit: NUMA {n}: MemFree {pas}, now "
                f"{gib(r.get('memfree_raw_bytes'))} GiB (room basis {gib(r['memfree_bytes'])} GiB), >= 2 MiB free "
                f"{gib(r['contiguous_before_bytes'])} -> {gib(r['contiguous_bytes'])} GiB, reclaimable page cache "
                f"(FilePages - Mapped - Shmem - Dirty - Writeback) {gib(r.get('reclaimable_before_bytes'))} -> "
                f"{gib(r.get('reclaimable_bytes'))} GiB, floor "
                f"{gib(r['floor_bytes'])} GiB, watermarks ({marks or '?'}); plan "
                f"{gib(r['plan_segments'] * seg)} GiB, asks {gib(r['ask_segments'] * seg)} GiB ("
                f"{gib(r['moved_out_segments'] * seg)} GiB less than its plan, {gib(r['moved_in_segments'] * seg)} "
                f"GiB more for the other nodes); compaction "
                f"{'not done (' + str(c['skipped']) + ')' if c.get('skipped') else 'done'}",
                file=sys.stderr,
                flush=True,
            )
        asked = sum(r["ask_segments"] for r in fit["nodes"].values())
        print(
            f"[kv-pool arena] {self.machine}: arena fit: asks {gib(asked * seg)} of the plan's "
            f"{gib(fit['planned_segments'] * seg)} GiB ({fit['unplaced_segments']} segments fit nowhere)",
            file=sys.stderr,
            flush=True,
        )

    def _say_shrink(
        self,
        numa: int,
        made: int,
        asked: int,
        stop: Optional[Mapping],
        later: Optional[int],
        earlier: Sequence[int],
    ) -> None:
        why = "?" if not stop else stop["at"]
        to = (
            f"NUMA {later}"
            if later is not None
            else (f"NUMA {list(earlier)} (topped up)" if earlier else "nowhere")
        )
        gib = lambda b: "?" if b is None else f"{b / (1 << 30):.1f}"  # noqa: E731
        st = stop or {}
        print(
            f"[kv-pool arena] {self.machine}: arena shrink: NUMA {numa} made {made} of {asked} segments ({why}; "
            f"MemFree {gib(st.get('memfree_bytes'))} GiB, floor {gib(st.get('floor_bytes'))} "
            f"GiB; no further reclaim pass): {asked - made} segments moved to {to}; {self._stop_parts(st)}"
            + (f" ({st['said']})" if st.get("said") else ""),
            file=sys.stderr,
            flush=True,
        )

    @staticmethod
    def _stop_parts(stop: Mapping) -> str:
        gib = lambda b: "?" if b is None else f"{b / (1 << 30):.1f}"  # noqa: E731
        return (
            f"the node then: MemFree {gib(stop.get('memfree_now_bytes'))} GiB, >= 2 MiB free "
            f"{gib(stop.get('contiguous_now_bytes'))} GiB, reclaimable page cache "
            f"{gib(stop.get('reclaimable_now_bytes'))} GiB, boost {gib(stop.get('boost_now_bytes'))} GiB"
        )

    def _reclaim(
        self, numa: int, nbytes: int, by_contiguous: bool = False, floor: Optional[int] = None
    ) -> dict:
        reclaim = getattr(self._driver, "reclaim", None)
        if reclaim is None:
            return {"node": int(numa), "skipped": "no reclaim here"}
        if floor is None:  # (a driver stand-in may take no floor)
            return reclaim(numa, nbytes, by_contiguous=by_contiguous)
        if getattr(self, "_pass_mode", None):  # (only then: a stand-in may take no `mode`)
            return reclaim(
                numa, nbytes, by_contiguous=by_contiguous, floor=int(floor), mode=self._pass_mode
            )
        if getattr(self, "_pass_prefer", False):  # (only then: a stand-in may take no `prefer`)
            return reclaim(numa, nbytes, by_contiguous=by_contiguous, floor=int(floor), prefer=True)
        return reclaim(numa, nbytes, by_contiguous=by_contiguous, floor=int(floor))

    def _bind_topup(self, numa: int, plan: int, floor: int) -> dict:
        """create's `bind_topup` on one node: its room by the fit's rule (fit_room_bytes) against its plan; short, with
        TOPUP_MIN_RECLAIMABLE_BYTES of reclaimable page cache left, `driver.bind_topup(numa, plan - room, floor)`.
        Returns {plan_bytes, made_before_bytes, made_after_bytes, reclaimable_before_bytes, run (numa_bind_topup's)}
        or with `skipped` (why it did not run); said in one line."""
        room = self._node_room(numa)
        contig = (
            None if getattr(self, "_room", "contiguous") == "memfree" else room.get("contiguous")
        )
        made = fit_room_bytes(room.get("memfree"), contig, floor)
        out = {
            "plan_bytes": int(plan),
            "made_before_bytes": made,
            "made_after_bytes": made,
            "reclaimable_before_bytes": room.get("reclaimable"),
        }
        run = getattr(self._driver, "bind_topup", None)
        if made is None:
            out["skipped"] = "the node's room is unknown"
        elif made >= plan:
            out["skipped"] = "paced made the plan"
        elif int(room.get("reclaimable") or 0) < TOPUP_MIN_RECLAIMABLE_BYTES:
            out["skipped"] = (
                f"reclaimable page cache {_gib(room.get('reclaimable'))} GiB, under "
                f"{_gib(TOPUP_MIN_RECLAIMABLE_BYTES)}"
            )
        elif run is None:
            out["skipped"] = "no bind top-up here"
        else:
            out["run"] = run(int(numa), int(plan) - int(made), int(floor))
            after = self._node_room(numa)
            out["made_after_bytes"] = fit_room_bytes(
                after.get("memfree"), None if contig is None else after.get("contiguous"), floor
            )
        print(
            f"[kv-pool arena] {self.machine}: bind top-up on NUMA {numa}: {bind_topup_text(out)}",
            file=sys.stderr,
            flush=True,
        )
        return out

    def _node_free(self, numa: int) -> Optional[int]:
        read = getattr(self._driver, "node_free", None)
        return None if read is None else read(int(numa))

    def _floor_stop(
        self, numa: int, floor: Optional[int], made: int, count: int, at: str, *, said: str = ""
    ) -> Optional[dict]:
        """A floored node's check (create / top_up): None while it may go on; else where it stopped ("before" a
        segment that would take MemFree below `floor`, "after" one that did, "out_of_memory"), its MemFree then,
        the floor, the segments it has and the bytes it is short of its ask. Unknown MemFree never stops it."""
        if floor is None:
            return None
        free = self._node_free(numa)
        if (
            getattr(self, "_room", "contiguous") == "available"
        ):  # blocks + reclaimable cache, the dynamic floor
            free = None if free is None else self._available(self._node_room(numa))
            floor = self._dyn_floor(numa, floor)
        seg = self.segment_bytes
        if at == "before" and (free is None or free - seg >= floor):
            return None
        if at == "after" and (free is None or free >= floor):
            return None
        kept = made - (1 if at == "after" else 0)
        out = {
            "at": at,
            "memfree_bytes": free,
            "floor_bytes": int(floor),
            "segments_made": kept,
            "segments_asked": int(count),
            "short_bytes": (int(count) - kept) * seg,
        }
        out.update(
            self._stop_facts(numa)
        )  # the node apart: whether a boost, its blocks or its cache stopped it
        if said:
            out["said"] = said
        return out

    def _stop_facts(self, numa: int) -> dict:
        """A stopped node's parts, bytes (None unknown): its MemFree, its free memory in blocks of 2 MiB and more, its
        reclaimable page cache and its zones' boost now -- the stop's `memfree_bytes` is their sum in an "available"
        fit."""
        room = self._node_room(numa)
        boost = sum(int(w.get("boost", 0)) for w in (room.get("watermarks") or {}).values())
        return {
            "memfree_now_bytes": room.get("memfree"),
            "contiguous_now_bytes": room.get("contiguous"),
            "reclaimable_now_bytes": room.get("reclaimable"),
            "boost_now_bytes": boost if room.get("watermarks") else None,
        }

    @staticmethod
    def _available(room: Mapping) -> Optional[int]:
        """fit_room "available"'s room before the floor: the node's free memory in blocks of 2 MiB and more (its
        MemFree where unknown -- one run's NUMA 1: 47.6 GiB of its MemFree in smaller blocks never came together) plus
        its reclaimable page cache."""
        base = room.get("contiguous") if room.get("contiguous") is not None else room.get("memfree")
        return None if base is None else int(base) + int(room.get("reclaimable") or 0)

    def _dyn_floor(self, numa: int, floor: int, marks: Optional[Mapping] = None) -> int:
        """The larger of `floor` and the node's zones' watermarks (the arena's `wmark`, high by default; boost included:
        /proc/zoneinfo's are the boosted ones) plus the arena's watermark margin, read now unless `marks` is given."""
        if marks is None:
            read = getattr(self._driver, "node_watermarks", None)
            marks = read(int(numa)) if read is not None else {}
        high = sum(int(w.get(getattr(self, "_wmark", "high"), 0)) for w in (marks or {}).values())
        return (
            max(int(floor), high + int(getattr(self, "_wmark_margin", 0))) if high else int(floor)
        )

    def _give_back_last(self, card: int, rows: List[dict]) -> None:
        """Unmap and release the segment just made (a floored node's "after" check), its export row closed."""
        va, size = self._maps.pop()
        self._call(card, self._driver.unmap, va, size)
        handle = self._handles.pop()
        self._call(card, self._driver.release, handle)
        row = rows.pop()
        if row.get("fd") is not None:
            with contextlib.suppress(OSError):
                os.close(int(row["fd"]))

    def _say_floor_stop(self, numa: int, stop: Mapping) -> None:
        gib = lambda b: "?" if b is None else f"{b / (1 << 30):.1f}"  # noqa: E731
        print(
            f"[kv-pool arena] {self.machine}: NUMA {numa}: stopped at its floor ({stop['at']}): MemFree "
            f"{gib(stop['memfree_bytes'])} GiB, floor {gib(stop['floor_bytes'])} GiB, kept "
            f"{stop['segments_made']} of {stop['segments_asked']} segments, short {gib(stop['short_bytes'])} GiB; "
            f"{self._stop_parts(stop)}" + (f" ({stop['said']})" if stop.get("said") else ""),
            file=sys.stderr,
            flush=True,
        )

    def top_up(
        self,
        numa: int,
        count: int,
        *,
        cards: Sequence[int],
        floor: Optional[int] = None,
        reclaim: bool = True,
    ) -> dict:
        """Add `count` segments to NUMA node `numa` -- the mover's early arena at attach (what the rule's plan
        asks beyond what the early arena holds) --, made as `create` makes a node's: the node's reclaim pass first
        (page cache, then compaction, each only when needed), one more pass for the rest at the first out-of-memory
        (sized by its contiguous shortfall, page cache included: `by_contiguous`), then what it has: never refused,
        the arena keeps what it holds (said). In an address range of their own, mapped for this CPU (and the arena's
        GPUs), exported like the others, their forwarding cards `cards` alternating on from the node's. The owner's
        alone, before anything was exported. `floor` (off: None): the node's MemFree floor, as `create`'s
        `floor_bytes` (checked before and after every segment, its passes fault nothing below it; `floor_stop` in the
        result). Without `reclaim` (create's `fit`: segments moved here after another node's out-of-memory) no pass at
        all: an out-of-memory keeps what it has. Returns {numa, asked_bytes, made_bytes, oom_after_segments, passes,
        s, extra_pass (extra_pass_report)}."""
        if not self.owner:
            raise ArenaError("only the process that allocated a cuMem arena adds segments to it")
        numa, count, seg = int(numa), max(0, int(count)), self.segment_bytes
        out = {
            "numa": numa,
            "asked_bytes": count * seg,
            "made_bytes": 0,
            "oom_after_segments": None,
            "passes": [],
            "s": 0.0,
            "extra_pass": None,
        }
        cards = [int(d) for d in cards]
        if count == 0:
            return out
        if not cards:
            raise ArenaError(f"NUMA {numa}: no GPU of this node to export its arena through")
        started = time.monotonic()
        drv = self._driver
        types = HANDLE_FABRIC | (HANDLE_POSIX_FD if self.posix_fd or not self._handles else 0)
        passes = [self._reclaim(numa, count * seg, floor=floor)] if reclaim else []
        if self.device_access:
            drv.use(cards[0])
        types = self._granularity(numa, types, cards[0])
        va = self._call(cards[0], drv.reserve, count * seg, self.align)
        self._vas.append((va, count * seg))
        rows, bases = self._exports.setdefault(numa, []), self._bases.setdefault(numa, [])
        forward = self._forward.setdefault(numa, [])
        first, made, stop = len(bases), 0, None
        while made < count:
            stop = self._floor_stop(numa, floor, made, count, "before")
            if stop is not None:
                break
            if self.device_access:
                drv.use(cards[(first + made) % len(cards)])
            try:
                handle, types = self._create_segment(numa, types, cards[0])
            except ArenaError as exc:
                if "OUT_OF_MEMORY" not in str(exc):
                    raise
                if (
                    reclaim and len(passes) == 1
                ):  # one more pass for the rest of the top-up, then this segment again
                    out["oom_after_segments"] = made
                    passes.append(
                        self._reclaim(numa, (count - made) * seg, by_contiguous=True, floor=floor)
                    )
                    continue
                print(
                    f"[kv-pool arena] {self.machine}: NUMA {numa}: the top-up made {made} of {count} segments "
                    f"({exc}; reclaim passes {passes_text(passes)}): the node keeps what it has",
                    file=sys.stderr,
                    flush=True,
                )
                break
            rows.append(
                {
                    "fabric": self._call(cards[0], drv.export, handle, "fabric").hex(),
                    "fd": self._call(cards[0], drv.export, handle, "posix_fd")
                    if types & HANDLE_POSIX_FD
                    else None,
                }
            )
            self._call(cards[0], drv.map, va + made * seg, seg, handle)
            self._maps.append((va + made * seg, seg))
            made += 1
            stop = self._floor_stop(numa, floor, made, count, "after")
            if stop is not None:  # this segment took the node below its floor: given back at once
                self._give_back_last(cards[0], rows)
                made -= 1
                stop["given_back"] = 1
                break
            bases.append(va + (made - 1) * seg)
            forward.append(cards[(first + made - 1) % len(cards)])
        if made:
            if self.device_access:
                drv.use(cards[0])
            self._call(
                cards[0],
                drv.set_access,
                va,
                made * seg,
                self.devices if self.device_access else [],
                numa if self.cpu_access else None,
            )
        else:
            for table in (self._bases, self._exports, self._forward):
                if not table.get(numa):
                    table.pop(numa, None)
        self.posix_fd = all(
            r["fd"] is not None for node_rows in self._exports.values() for r in node_rows
        )
        out.update(
            made_bytes=made * seg,
            passes=[dict(p) for p in passes],
            s=round(time.monotonic() - started, 3),
            extra_pass=extra_pass_report(passes, out["oom_after_segments"], made),
        )
        if floor is not None:
            out.update(floor_bytes=int(floor), floor_stop=stop)
            if stop is not None:
                self._say_floor_stop(numa, stop)
        return out

    def release_top(self, numa: int, count: int) -> int:
        """Give back the top `count` segments of NUMA node `numa`, highest first: unmapped and released (counted,
        `tally`) -- their memory is the kernel's again at once --, their export rows (POSIX FDs closed), bases and
        forwarding cards gone; the address range stays reserved until close. The owner's alone, and only before
        anything was exported or mapped elsewhere (the mover's early arena: its watchdog and its release at attach).
        A node left without segments leaves the arena. Returns the bytes given back."""
        if not self.owner:
            raise ArenaError(
                "only the process that allocated a cuMem arena gives its segments back"
            )
        numa = int(numa)
        bases = self._bases.get(numa, [])
        n = min(max(0, int(count)), len(bases))
        for _ in range(n):
            va = bases.pop()
            i = self._maps.index((va, self.segment_bytes))
            tally("unmap")
            self._driver.unmap(va, self.segment_bytes)
            del self._maps[i]
            handle = self._handles.pop(i)
            tally("release")
            self._driver.release(handle)
            row = self._exports[numa].pop()
            if row.get("fd") is not None:
                with contextlib.suppress(OSError):
                    os.close(int(row["fd"]))
            self._forward[numa].pop()
        if not bases:
            for table in (self._bases, self._exports, self._forward):
                table.pop(numa, None)
        return n * self.segment_bytes

    def _call(self, card: int, fn, *args):
        """One driver call of the owner (counted, `tally`); repeated once in `card`'s primary context if the driver
        wants one."""
        tally(getattr(fn, "__name__", ""))
        try:
            return fn(*args)
        except ArenaError as exc:
            if "INVALID_CONTEXT" not in str(exc) or self.context_device is not None:
                raise
            self._driver.use(card)
            self.context_device = int(card)
            tally(getattr(fn, "__name__", ""))
            return fn(*args)

    def _granularity(self, numa: int, types: int, card: int) -> int:
        """Set self.align for `types`; FABRIC only if the driver refuses FABRIC + POSIX FD. Returns the types used."""
        try:
            gran = self._call(card, self._driver.granularity, numa, types)
        except ArenaError:
            if types == HANDLE_FABRIC:
                raise
            types = HANDLE_FABRIC
            gran = self._call(card, self._driver.granularity, numa, types)
        if self.segment_bytes % gran:
            raise ArenaError(
                f"a {self.segment_bytes} B segment is not a multiple of the {gran} B granularity"
            )
        self.align = max(self.align, int(gran))
        return types

    def _create_segment(self, numa: int, types: int, card: int) -> Tuple[int, int]:
        """(handle, handle types used): FABRIC only from the first segment on if the driver refuses both types (out of
        memory is not a refusal of the types: it goes to the caller, to reclaim and try again). Every cuMemCreate is
        timed (create_stats: the kernel's reclaim and migration for it run inside it)."""
        t0 = time.perf_counter()
        try:
            handle = self._call(card, self._driver.create, self.segment_bytes, numa, types)
        except ArenaError as exc:
            if "OUT_OF_MEMORY" in str(exc) or not types & HANDLE_POSIX_FD or self._handles:
                self._note_create(numa, time.perf_counter() - t0)
                raise
            types = HANDLE_FABRIC
            handle = self._call(card, self._driver.create, self.segment_bytes, numa, types)
        self._note_create(numa, time.perf_counter() - t0)
        self._handles.append(handle)
        return handle, types

    @classmethod
    def import_export(
        cls,
        export: dict,
        *,
        handle: str = "posix_fd",
        device: Optional[int] = None,
        cpu_access: bool = False,
        driver=None,
        close_fds: bool = True,
    ) -> "CuMemArena":
        """Map another process's cuMem arena: by POSIX FD (this machine: `export` holds FDs valid in THIS process,
        received over the mover's socket; closed once imported) or by FABRIC handle (any machine of the rack).
        Access for `device` (its copy engine) and / or this CPU: one reservation and one set-access per NUMA node, one
        import and one map per segment (a segment is one allocation of its owner's: the fewest maps there can be),
        each counted (`tally`) and timed (`import_cost`)."""
        if export.get("kind") != cls.kind:
            raise ArenaError(f"not a cuMem arena export: {export.get('kind')!r}")
        if handle not in ("posix_fd", "fabric"):
            raise ArenaError(f"import by {handle!r}: posix_fd or fabric")
        if device is None and not cpu_access:
            raise ArenaError("an import needs a device or CPU access")
        drv = driver if driver is not None else CuMemDriver()
        if device is not None:
            drv.use(int(device))
        seg = int(export["segment_bytes"])
        arena = cls(
            export["machine"],
            seg,
            drv,
            owner=False,
            cpu_access=cpu_access,
            device_access=device is not None,
            devices=() if device is None else (int(device),),
        )
        arena.align = int(export.get("align") or seg)
        reserve_align = max(arena.align, min(IMPORT_ALIGN_BYTES, 1 << (seg.bit_length() - 1)))
        cost = dict(
            segments=0, bytes=0, nodes=0, reserve_s=0.0, import_s=0.0, map_s=0.0, access_s=0.0
        )
        started = time.perf_counter()
        fds, kinds = [], set()

        def timed(what: str, kind: str, fn, *args):
            t0 = time.perf_counter()
            tally(kind)
            out = fn(*args)
            cost[what] += time.perf_counter() - t0
            return out

        try:
            for key, rows in sorted(export["numa"].items(), key=lambda kv: int(kv[0])):
                numa = int(key)
                va = timed("reserve_s", "reserve", drv.reserve, len(rows) * seg, reserve_align)
                arena._vas.append((va, len(rows) * seg))
                for s, row in enumerate(rows):
                    # A segment without an FD (the owner's driver refused POSIX FDs) comes in by FABRIC here too.
                    if handle == "posix_fd" and row.get("fd") is not None:
                        fds.append(int(row["fd"]))
                        h = timed(
                            "import_s",
                            "import_handle",
                            drv.import_handle,
                            int(row["fd"]),
                            "posix_fd",
                        )
                        kinds.add("posix_fd")
                    else:
                        h = timed(
                            "import_s",
                            "import_handle",
                            drv.import_handle,
                            bytes.fromhex(row["fabric"]),
                            "fabric",
                        )
                        kinds.add("fabric")
                    arena._handles.append(h)
                    timed("map_s", "map", drv.map, va + s * seg, seg, h)
                    arena._maps.append((va + s * seg, seg))
                    cost["segments"] += 1
                    cost["bytes"] += seg
                timed(
                    "access_s",
                    "set_access",
                    drv.set_access,
                    va,
                    len(rows) * seg,
                    [] if device is None else [int(device)],
                    numa if cpu_access else None,
                )
                cost["nodes"] += 1
                arena._bases[numa] = [va + s * seg for s in range(len(rows))]
                arena._forward[numa] = [int(row.get("forward", -1)) for row in rows]
            arena.import_handle_kind = "+".join(sorted(kinds))
            cost["total_s"] = time.perf_counter() - started
            arena.import_cost = cost
        except BaseException:
            arena.close()
            raise
        finally:
            if close_fds:
                for fd in fds:
                    with contextlib.suppress(OSError):
                        os.close(fd)
        return arena

    def export(self) -> dict:
        if not self.owner:
            raise ArenaError("only the process that allocated a cuMem arena exports it")
        numa = {}
        for n, rows in self._exports.items():
            numa[str(n)] = [
                {"seg": s, "fabric": r["fabric"], "fd": r["fd"], "forward": self._forward[n][s]}
                for s, r in enumerate(rows)
            ]
        return {
            "kind": self.kind,
            "machine": self.machine,
            "pid": os.getpid(),
            "segment_bytes": self.segment_bytes,
            "grain_bytes": GRAIN_BYTES,
            "align": self.align,
            "posix_fd": self.posix_fd,
            "numa": numa,
            "made": {str(n): dict(m) for n, m in self.made.items()},
        }

    def selftest_copier(self) -> Tuple[Optional[CopyFn], int]:
        if not self.device_access or not self.devices:
            return None, 0
        self._driver.use(self.devices[0])
        if not self._scratch:
            self._scratch = self._driver.device_alloc(SELFTEST_WINDOW)
        return self._driver.copy_sync, self._scratch

    def close(self) -> None:
        """Unmap, release and free in reverse order; close the exported FDs. Errors are collected, then raised."""
        errors = []
        for call, args in (
            ([(self._driver.device_free, (self._scratch,))] if self._scratch else [])
            + [(self._driver.unmap, m) for m in reversed(self._maps)]
            + [(self._driver.release, (h,)) for h in reversed(self._handles)]
            + [(self._driver.free_va, v) for v in reversed(self._vas)]
        ):
            tally(getattr(call, "__name__", ""))
            try:
                call(*args)
            except Exception as exc:  # noqa: BLE001 - keep tearing down, report once
                errors.append(f"{getattr(call, '__name__', call)}: {exc}")
        for rows in self._exports.values():
            for r in rows:
                if r.get("fd") is not None:
                    with contextlib.suppress(OSError):
                        os.close(int(r["fd"]))
        self._scratch, self._maps, self._handles, self._vas, self._exports = 0, [], [], [], {}
        super().close()
        if errors:
            raise ArenaError(f"closing the cuMem arena of {self.machine}: {errors}")

    @classmethod
    def assemble(
        cls,
        machine: str,
        slices: Sequence[Mapping],
        *,
        forward: Optional[Sequence[Optional[int]]] = None,
        driver=None,
        cpu_access: bool = True,
    ) -> "CuMemArena":
        """One machine arena out of slices other processes allocated -- each engine its own, in its GPU's context, so
        that GPU forwards it over NVLink (an allocation made without a context is forwarded by its NUMA node's first
        GPU only). `slices`: their exports in order, every segment with a POSIX FD valid in this
        process (received as SCM_RIGHTS; kept open and closed with the arena, which exports them again); `forward[i]`
        (None: keep the export's): slice i's forwarding card in this machine's numbering. A NUMA node's segments are
        its slices' in that order, in one VA range, mapped for this CPU (no CUDA context). The imports hold the memory:
        a slice's owner may close its handles, or exit, and the arena stays whole."""
        merged: Dict[str, List[dict]] = {}
        made: Dict[int, dict] = {}
        seg = align = 0
        for i, sl in enumerate(slices):
            for key, m in (sl.get("made") or {}).items():
                row = made.setdefault(int(key), made_row(0, 0, []))
                row["planned_bytes"] += int(m.get("planned_bytes", 0))
                row["created_bytes"] += int(m.get("created_bytes", 0))
                row["reclaim"] += [dict(p, slice=i) for p in m.get("reclaim", [])]
            if sl.get("kind") != cls.kind:
                raise ArenaError(f"slice {i}: not a cuMem arena export ({sl.get('kind')!r})")
            if seg and int(sl["segment_bytes"]) != seg:
                raise ArenaError(
                    f"slice {i}: segments of {sl['segment_bytes']} B, the others {seg} B"
                )
            seg = int(sl["segment_bytes"])
            align = max(align, int(sl.get("align") or seg))
            for key, rows in sorted(sl["numa"].items(), key=lambda kv: int(kv[0])):
                for row in rows:
                    if row.get("fd") is None:
                        raise ArenaError(
                            f"slice {i}: a segment without a POSIX FD (the mover maps slices by FD)"
                        )
                    card = (
                        row.get("forward", -1)
                        if forward is None or forward[i] is None
                        else forward[i]
                    )
                    merged.setdefault(str(int(key)), []).append(dict(row, forward=int(card)))
        if not merged:
            raise ArenaError("no slices to assemble")
        export = {
            "kind": cls.kind,
            "machine": machine,
            "segment_bytes": seg,
            "align": align,
            "numa": merged,
        }
        arena = cls.import_export(
            export, handle="posix_fd", cpu_access=cpu_access, driver=driver, close_fds=False
        )
        arena.owner = True  # it exports the slices again, under its own name
        arena.posix_fd = True
        arena.slices = len(slices)
        arena._exports = {
            int(k): [{"fabric": r["fabric"], "fd": int(r["fd"])} for r in rows]
            for k, rows in merged.items()
        }
        arena.made = {
            n: made_row(m["planned_bytes"], m["created_bytes"], m["reclaim"])
            for n, m in made.items()
        }
        return arena

    def describe(self) -> dict:
        out = super().describe()
        out.update(
            posix_fd=self.posix_fd,
            align=self.align,
            import_by=self.import_handle_kind or None,
            context_device=self.context_device,
            forward={n: list(v) for n, v in self._forward.items()},
            slices=getattr(self, "slices", 0),
            made={n: dict(m) for n, m in self.made.items()},
        )
        return out


# ---------------------------------------------------------------------------------------------------------------
# GPU memory (spare HBM of a rank) as an arena


#: A device arena's grains carry location DEVICE_LOCATION_BASE + device in `Grains.numa`: the directory keys free lists
#: by (machine, location) as it does host NUMA nodes, and no host NUMA id comes near it.
DEVICE_LOCATION_BASE = 1 << 16
DEVICE_ALIGN_BYTES = 2 << 20

#: Every cuMem call this process made through an arena -- made, imported or closed --, by driver method: the counters
#: the engines' stats lines carry (with TRTLLM_KV_POOL_IMPORT_AT_START an engine maps nothing once it serves).
CUMEM_CALLS = (
    "create",
    "import_handle",
    "reserve",
    "map",
    "set_access",
    "unmap",
    "release",
    "free_va",
)
_cumem_calls = dict.fromkeys(CUMEM_CALLS, 0)
_cumem_lock = threading.Lock()
#: An importer's address reservation is aligned to at least this (up to its segment size): room for the driver's
#: largest GPU page sizes over the mapping, whatever the allocation's own granularity.
IMPORT_ALIGN_BYTES = 1 << 30


def tally(kind: str, n: int = 1) -> None:
    """One more cuMem call of `kind` (CUMEM_CALLS) by this process."""
    if kind in _cumem_calls:
        with _cumem_lock:
            _cumem_calls[kind] += int(n)


def cumem_calls() -> Dict[str, int]:
    """This process's cuMem calls through its arenas so far, by driver method (`tally`)."""
    with _cumem_lock:
        return dict(_cumem_calls)


def cumem_since(start: Optional[Mapping[str, int]]) -> Optional[Dict[str, int]]:
    """This process's cuMem calls since `start` (an earlier `cumem_calls`), by driver method; None without one."""
    if start is None:
        return None
    now = cumem_calls()
    return {k: now[k] - int(start.get(k, 0)) for k in now}


def device_location(device: int) -> int:
    return DEVICE_LOCATION_BASE + int(device)


def is_device_location(location: int) -> bool:
    return int(location) >= DEVICE_LOCATION_BASE


def location_device(location: int) -> int:
    if not is_device_location(location):
        raise ArenaError(f"location {location} is a host NUMA node, not a GPU")
    return int(location) - DEVICE_LOCATION_BASE


def plan_device_bytes(
    free_bytes: int,
    reserve_bytes: int,
    *,
    cap_bytes: int = 0,
    min_bytes: int = 1 << 30,
    align: int = DEVICE_ALIGN_BYTES,
) -> Tuple[int, str]:
    """Bytes of a GPU's free memory to give its device arena, or 0 and why not: free - reserve, at most `cap_bytes`
    (0: no cap), rounded down to `align` (a multiple of the grain); 0 under `min_bytes` (hbm_lend.plan_lend_bytes's
    rule, the mainline lender's)."""
    size = int(free_bytes) - int(reserve_bytes)
    if cap_bytes > 0:
        size = min(size, int(cap_bytes))
    size = max(0, size) // int(align) * int(align)
    if size <= 0 or size < int(min_bytes):
        return 0, (
            f"{free_bytes / (1 << 30):.1f} GiB free leaves {max(0, size) / (1 << 30):.1f} GiB above the "
            f"{reserve_bytes / (1 << 30):.1f} GiB reserve, under the {min_bytes / (1 << 30):.1f} GiB minimum"
        )
    return size, ""


class CuMemDeviceArena(CuMemArena):
    """One GPU's spare memory as an arena of the pool (kind `cumem_device`): cuMemCreate(location DEVICE) with a FABRIC
    handle (hbm_lend.py's `vmm_fabric` allocation), mapped for that GPU in its owner -- the engine rank whose device it
    is, after its KV pool is sized and warmup has run, so no second CUDA context takes the GPU's memory. Its grains name
    location `device_location(device)`; readers on any machine import the FABRIC handles (`import_export`, as for a
    host arena) and copy with their copy engines over NVLink. No process has CPU access to it: the mover cannot sign or
    check its grains, so the writer reads a landing back into its check area for the mover (as a load's read-back), and
    `selftest` does not apply. One segment of all of it by default (no rounding loss); the export carries no POSIX
    FDs."""

    kind = "cumem_device"

    def __init__(
        self,
        machine: str,
        segment_bytes: int,
        driver,
        *,
        owner: bool,
        cpu_access: bool,
        device_access: bool,
        devices: Sequence[int] = (),
    ):
        super().__init__(
            machine,
            segment_bytes,
            driver,
            owner=owner,
            cpu_access=cpu_access,
            device_access=device_access,
            devices=devices,
        )
        self.device = -1
        self.location = -1
        self.owner_name = ""

    @classmethod
    def create(
        cls,
        machine: str,
        device: int,
        nbytes: int,
        *,
        segment_bytes: Optional[int] = None,
        driver=None,
        owner_name: str = "",
    ) -> "CuMemDeviceArena":
        """`nbytes` of GPU `device`'s memory, rounded down to whole segments: `segment_bytes` (a multiple of the
        grain and the allocation granularity), by default one segment of all of it."""
        drv = driver if driver is not None else CuMemDriver()
        drv.use(int(device))
        gran = int(drv.granularity(0, HANDLE_FABRIC, device=int(device)))
        unit = math.lcm(gran, GRAIN_BYTES)
        seg = int(segment_bytes) if segment_bytes else int(nbytes) // unit * unit
        if seg <= 0 or seg % unit:
            raise ArenaError(
                f"device arena segments of {seg} B: a multiple of {unit} B (grain and granularity)"
            )
        count = int(nbytes) // seg
        if count <= 0:
            raise ArenaError(f"GPU {device}: {nbytes} B is less than one {seg} B segment")
        arena = cls(
            machine,
            seg,
            drv,
            owner=True,
            cpu_access=False,
            device_access=True,
            devices=(int(device),),
        )
        arena.device, arena.location, arena.owner_name = (
            int(device),
            device_location(device),
            str(owner_name),
        )
        arena.align = max(gran, DEVICE_ALIGN_BYTES)
        try:
            tally("reserve")
            va = drv.reserve(count * seg, arena.align)
            arena._vas.append((va, count * seg))
            rows = arena._exports.setdefault(arena.location, [])
            for s in range(count):
                tally("create")
                handle = drv.create(seg, 0, HANDLE_FABRIC, device=int(device))
                arena._handles.append(handle)
                rows.append({"fabric": drv.export(handle, "fabric").hex(), "fd": None})
                tally("map")
                drv.map(va + s * seg, seg, handle)
                arena._maps.append((va + s * seg, seg))
            tally("set_access")
            drv.set_access(va, count * seg, [int(device)], None)
            arena._bases[arena.location] = [va + s * seg for s in range(count)]
            arena._forward[arena.location] = [int(device)] * count
        except BaseException:
            arena.close()
            raise
        return arena

    @classmethod
    def import_export(
        cls,
        export: dict,
        *,
        handle: str = "fabric",
        device: Optional[int] = None,
        cpu_access: bool = False,
        driver=None,
        close_fds: bool = True,
    ) -> "CuMemDeviceArena":
        """Map another rank's device arena by its FABRIC handles (any machine of the rack, this one included)."""
        arena = super().import_export(
            export,
            handle="fabric",
            device=device,
            cpu_access=cpu_access,
            driver=driver,
            close_fds=close_fds,
        )
        arena.device, arena.location = int(export["device"]), int(export["location"])
        arena.owner_name = str(export.get("owner", ""))
        return arena

    def export(self) -> dict:
        out = super().export()
        out.update(
            device=self.device, location=self.location, owner=self.owner_name, posix_fd=False
        )
        return out

    def selftest(self, *args, **kwargs) -> dict:
        raise ArenaError(
            "a device arena has no CPU access: its bytes are checked through a read-back"
        )

    def describe(self) -> dict:
        out = super().describe()
        out.update(device=self.device, location=self.location, owner=self.owner_name)
        return out


def create_device_arena(
    machine: str,
    device: int,
    *,
    reserve_bytes: int,
    cap_bytes: int = 0,
    min_bytes: int = 1 << 30,
    segment_bytes: Optional[int] = None,
    owner_name: str = "",
    driver=None,
    free_bytes: Optional[int] = None,
) -> Tuple[Optional[CuMemDeviceArena], str]:
    """(the arena, "") from GPU `device`'s free memory now (cuMemGetInfo in its context, or `free_bytes`) by
    `plan_device_bytes`, or (None, why not). Called by the rank that owns the GPU once its KV pool is sized and
    warmup has run (where hbm_lend.HbmLender lends)."""
    drv = driver if driver is not None else CuMemDriver()
    drv.use(int(device))
    free = int(drv.mem_info()[0]) if free_bytes is None else int(free_bytes)
    size, why = plan_device_bytes(free, reserve_bytes, cap_bytes=cap_bytes, min_bytes=min_bytes)
    if not size:
        return None, why
    return CuMemDeviceArena.create(
        machine, device, size, segment_bytes=segment_bytes, driver=drv, owner_name=owner_name
    ), ""


# ---------------------------------------------------------------------------------------------------------------
# private memory of one process (options 3 and Mooncake)

_libc = ctypes.CDLL(None, use_errno=True)
_libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.prctl.argtypes = [
    ctypes.c_int,
    ctypes.c_ulong,
    ctypes.c_ulong,
    ctypes.c_ulong,
    ctypes.c_ulong,
]
MADV_DONTFORK = 10
MADV_HUGEPAGE = 14
MADV_POPULATE_WRITE = 23
PR_SET_PTRACER = 0x59616D61
PR_SET_PTRACER_ANY = (1 << 64) - 1
MPOL_DEFAULT, MPOL_PREFERRED, MPOL_BIND = 0, 1, 2
MPOL_PREFERRED_MANY = 5  # Linux 5.15+: prefer the nodes of the mask, fall back to any other
_SYSCALLS = {
    "aarch64": {"mbind": 235, "set_mempolicy": 237, "move_pages": 239},
    "x86_64": {"mbind": 237, "set_mempolicy": 238, "move_pages": 279},
}


def _syscall(name: str, *args) -> int:
    nr = _SYSCALLS.get(platform.machine(), {}).get(name)
    if nr is None:
        return -1
    _libc.syscall.restype = ctypes.c_long
    return int(_libc.syscall(ctypes.c_long(nr), *args))


def _nodemask(node: int):
    mask = (ctypes.c_ulong * 4)()
    mask[int(node) // 64] = 1 << (int(node) % 64)
    return mask


def numa_prefer(address: int, length: int, node: int) -> bool:
    """mbind(MPOL_PREFERRED, node) over the range, before its pages are first touched (preferred, not bound: a node
    short of memory falls back to the other one instead of an OOM kill)."""
    return (
        _syscall(
            "mbind",
            ctypes.c_void_p(int(address)),
            ctypes.c_ulong(int(length)),
            ctypes.c_int(MPOL_PREFERRED),
            _nodemask(node),
            ctypes.c_ulong(256 + 1),
            ctypes.c_uint(0),
        )
        == 0
    )


def numa_bind(address: int, length: int, node: int) -> bool:
    """mbind(MPOL_BIND, node) over the range before its pages are first touched: they come from `node` or not at all
    (numa_reclaim uses it to make the kernel reclaim that node's page cache)."""
    return (
        _syscall(
            "mbind",
            ctypes.c_void_p(int(address)),
            ctypes.c_ulong(int(length)),
            ctypes.c_int(MPOL_BIND),
            _nodemask(node),
            ctypes.c_ulong(256 + 1),
            ctypes.c_uint(0),
        )
        == 0
    )


def numa_prefer_range(address: int, length: int, node: int) -> str:
    """Prefer NUMA node `node` for the range's pages before they are first touched -- MPOL_PREFERRED_MANY, else
    MPOL_PREFERRED (older kernels) --: a fault that finds the node short takes another node's page, never wakes the
    OOM killer as an MPOL_BIND fault would. Returns the mode set ("preferred_many" / "preferred"), "" if refused."""
    for mode, name in ((MPOL_PREFERRED_MANY, "preferred_many"), (MPOL_PREFERRED, "preferred")):
        if (
            _syscall(
                "mbind",
                ctypes.c_void_p(int(address)),
                ctypes.c_ulong(int(length)),
                ctypes.c_int(mode),
                _nodemask(node),
                ctypes.c_ulong(256 + 1),
                ctypes.c_uint(0),
            )
            == 0
        ):
            return name
    return ""


def node_meminfo(node: int) -> Dict[str, int]:
    """/sys/devices/system/node/node<node>/meminfo, bytes ({} if unreadable)."""
    out: Dict[str, int] = {}
    try:
        with open(f"/sys/devices/system/node/node{int(node)}/meminfo") as f:
            for line in f:
                parts = (
                    line.split()
                )  # "Node 0 MemFree:   123456 kB" (counts like HugePages_Total have no unit)
                if len(parts) >= 4:
                    out[parts[2].rstrip(":")] = int(parts[3]) * (
                        1024 if parts[4:5] == ["kB"] else 1
                    )
    except (OSError, ValueError):
        return {}
    return out


def node_reclaimable(info: Mapping[str, int]) -> Optional[int]:
    """A node's page cache the kernel can reclaim without a write-back or an unmap: FilePages less Mapped, Shmem,
    Dirty and Writeback (node_clean_cache counts mapped pages too: a pass after an out-of-memory faulted
    against clean cache that did not give way). None without FilePages."""
    if "FilePages" not in info:
        return None
    return max(
        0,
        info["FilePages"]
        - info.get("Mapped", 0)
        - info.get("Shmem", 0)
        - info.get("Dirty", 0)
        - info.get("Writeback", 0),
    )


def node_clean_cache(info: Mapping[str, int]) -> int:
    """The page cache the kernel can drop on a node without writing it back: file pages less dirty and in-flight."""
    return max(
        0,
        info.get("Active(file)", 0)
        + info.get("Inactive(file)", 0)
        - info.get("Dirty", 0)
        - info.get("Writeback", 0),
    )


def _populate(view: np.ndarray, address: int, length: int) -> None:
    """Fault every page of the range in (MADV_POPULATE_WRITE; a write a page on kernels without it, < 5.14)."""
    if _libc.madvise(ctypes.c_void_p(int(address)), int(length), MADV_POPULATE_WRITE) != 0:
        err = ctypes.get_errno()
        if err != errno.EINVAL:
            raise OSError(err, f"faulting {length} B in: {os.strerror(err)}")
        view[:: mmap.PAGESIZE] = 1


def _node_mark(marks: Mapping[str, Mapping[str, int]], which: str) -> int:
    """A node's watermark `which` (min / low / high), bytes: its zones' summed, zoneinfo's (boost included)."""
    return sum(int(w.get(which, 0)) for w in (marks or {}).values())


def _fault_pass(
    node: int,
    target: int,
    *,
    chunk: int,
    safety: int,
    meminfo,
    bind,
    populate,
    hugepage: bool,
    floor: Optional[int] = None,
    prefer: bool = False,
    landed=None,
    mode: Optional[str] = None,
    marks=None,
    prefer_bind=None,
    clock=time.monotonic,
    sleep=time.sleep,
) -> dict:
    """Fault up to `target` bytes of anonymous memory bound (MPOL_BIND) to node `node` in `chunk` mappings, held until
    all are in, then unmap them all. `hugepage`: each mapping MADV_HUGEPAGE first, so its faults take huge pages and,
    as THP's defrag allows, compact the node for them. Never more than the node's free + clean page cache less
    `safety` (an MPOL_BIND fault the node cannot meet would wake the OOM killer), re-read before each chunk; with
    `floor`, never more than the node's MemFree less `floor`: the page cache not counted (one run: its
    pass held the node's MemFree at 11-12 GiB for 10-70 s, the engines on it; the kernel reclaims page cache for
    such faults only near its watermarks, so a floored pass may reclaim little -- the fit after it plans with what
    the node has). `prefer` (the fit's TRTLLM_KV_POOL_ARENA_FIT_PASS_PREFER, off by default; after an 11-node run
    whose floored pass stopped at MemFree - 20 GiB with no boost and left 188 GiB of reclaimable cache on
    NUMA 0): every chunk preferred to the node (`bind` is then numa_prefer_range, never MPOL_BIND), and with a floor
    the room is the node's MemFree plus its reclaimable page cache (node_reclaimable) less the floor -- the faults go
    below the kernel's low watermark so that it reclaims, and a node that cannot lends another node's page instead of
    waking the OOM killer; where each chunk's pages landed is sampled (`landed`, page_nodes: {node: pages}). `mode`
    (PASS_MODES, with a floor; None: `prefer` decides): "prefer" as `prefer`; "paced" too, each chunk first waiting
    for the node's MemFree while it is below its low watermark + the chunk + PACE_MARGIN_BYTES (`marks`:
    zone_watermarks, re-read; `sleep` / `clock`) -- `waits` {chunks, s, stalls, gave_up}; "bind" faults with `bind`
    (MPOL_BIND) while the node's MemFree + reclaimable page cache - the chunk stays at max(floor, its high watermark,
    boost included) or above, both re-read before each chunk -- `stop` says what ended it ("line", "slow": a chunk
    over BIND_SLOW_S, the rest then faulted with `prefer_bind`, or "done") and `line` the numbers at the stop.
    Returns touched_bytes, huge_bytes (the node's AnonHugePages the pass raised), s, landed (with `prefer` or a
    mode), and short_bytes (floor_stop with a floor) / skipped if it stopped."""
    if mode is not None and mode not in PASS_MODES:
        raise ValueError(f"pass mode {mode!r}: one of {PASS_MODES}")
    prefer = bool(prefer) or mode in ("prefer", "paced")
    marks = marks or zone_watermarks
    t0 = time.monotonic()
    page = mmap.PAGESIZE
    info = meminfo(node)
    huge0 = info.get("AnonHugePages", 0)
    out = {"touched_bytes": 0, "huge_bytes": 0}
    maps: List[mmap.mmap] = []
    view = None
    touched = 0
    binding = mode == "bind" and floor is not None
    if mode is not None:
        out["mode"] = mode
    try:
        while touched < target:
            size = -(-min(int(chunk), target - touched) // page) * page
            if binding:  # what MPOL_BIND can take back: reclaimable cache (no shmem / mapped / dirty), the line above
                line = max(int(floor), _node_mark(marks(node), "high"))
                room = info.get("MemFree", 0) + int(node_reclaimable(info) or 0) - line
                if room < size:
                    out.update(
                        stop="line",
                        line={
                            "memfree": info.get("MemFree", 0),
                            "line": line,
                            "reclaimable": int(node_reclaimable(info) or 0),
                        },
                    )
                    out["short_bytes"] = target - touched
                    out["floor_stop"] = True
                    break
            elif floor is None:
                room = info.get("MemFree", 0) + node_clean_cache(info) - int(safety)
            elif prefer:  # the page cache counted: the faults make the kernel reclaim it
                room = info.get("MemFree", 0) + int(node_reclaimable(info) or 0) - int(floor)
            else:  # a floored node: its MemFree never below the floor, its page cache not counted
                room = info.get("MemFree", 0) - int(floor)
            if not binding and room < size:
                out["short_bytes"] = target - touched
                if floor is not None:
                    out["floor_stop"] = True
                break
            if mode == "paced":
                info = _pace(
                    node,
                    size,
                    info,
                    meminfo,
                    marks,
                    out.setdefault("waits", {"chunks": 0, "s": 0.0, "stalls": 0, "gave_up": False}),
                    clock,
                    sleep,
                )
            m = mmap.mmap(
                -1,
                size,
                flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            maps.append(m)
            view = np.frombuffer(m, dtype=np.uint8)
            base = int(view.ctypes.data)
            if not (bind if binding or not prefer_bind else prefer_bind)(base, size, node):
                out["skipped"] = (
                    f"mbind {'MPOL_BIND' if binding or not prefer else 'MPOL_PREFERRED'} to node {node} "
                    f"refused: {os.strerror(ctypes.get_errno() or 0)}"
                )
                break
            if hugepage:
                _libc.madvise(ctypes.c_void_p(base), size, MADV_HUGEPAGE)
            c0 = clock()
            try:
                populate(view, base, size)
            except OSError as exc:
                out["skipped"] = f"faulting in on node {node} failed: {exc}"
                break
            touched += size
            if (
                binding and clock() - c0 > BIND_SLOW_S and prefer_bind is not None
            ):  # direct reclaim struggles
                binding, prefer = False, True
                out.update(stop="slow", slow_after_bytes=touched)
            if prefer or mode is not None:
                where = (landed or page_nodes)(base, size)
                acc = out.setdefault("landed", {})
                for k, v in (where or {}).items():
                    acc[int(k)] = acc.get(int(k), 0) + int(v)
            info = meminfo(node) or info
        out["huge_bytes"] = max(0, info.get("AnonHugePages", 0) - huge0)
        if mode == "bind" and "stop" not in out and "skipped" not in out:
            out["stop"] = "done"
    finally:
        view = None  # the one view alive (the last chunk's) first: an mmap a view still holds refuses to close
        for m in maps:
            with contextlib.suppress(
                BufferError, ValueError
            ):  # (a traceback in flight may hold a view)
                m.close()
        maps.clear()
    out["touched_bytes"] = touched
    out["s"] = round(time.monotonic() - t0, 3)
    return out


def _pace(
    node: int, size: int, info: Mapping[str, int], meminfo, marks, waits: dict, clock, sleep
) -> Mapping:
    """paced (_fault_pass): wait while node `node`'s MemFree less `size` is below its low watermark (boost included)
    + PACE_MARGIN_BYTES, until it gave nothing back (MemFree up or page cache down) for PACE_STALL_S, or the pass
    waited PACE_MAX_S in all (`waits["gave_up"]` from then on). Returns the node's meminfo now."""
    if waits.get("gave_up"):
        return info
    want = _node_mark(marks(node), "low") + int(size) + PACE_MARGIN_BYTES
    if info.get("MemFree", 0) >= want:
        return info
    waits["chunks"] += 1
    t0 = last = clock()
    seen = (info.get("MemFree", 0), info.get("FilePages", 0))
    while info.get("MemFree", 0) < want:
        if waits["s"] + (clock() - t0) >= PACE_MAX_S:
            waits["gave_up"] = True
            break
        sleep(PACE_POLL_S)
        info = meminfo(node) or info
        now = (info.get("MemFree", 0), info.get("FilePages", 0))
        if now[0] > seen[0] or now[1] < seen[1]:  # kswapd gave something back
            seen, last = now, clock()
        elif clock() - last >= PACE_STALL_S:
            waits["stalls"] += 1
            break
    waits["s"] = round(waits["s"] + clock() - t0, 3)
    return info


def _gib(b: Optional[int]) -> str:
    return "?" if b is None else f"{b / (1 << 30):.1f}"


@contextlib.contextmanager
def bound_thread(node: int):
    """The calling thread's allocations bound to `node` inside the block (set_mempolicy(MPOL_BIND); MPOL_DEFAULT again
    after): numa_bind_topup's way where mbind on the range is refused. Yields whether the kernel took it."""
    ok = (
        _syscall("set_mempolicy", ctypes.c_int(MPOL_BIND), _nodemask(node), ctypes.c_ulong(256 + 1))
        == 0
    )
    try:
        yield ok
    finally:
        if ok:
            _syscall("set_mempolicy", ctypes.c_int(MPOL_DEFAULT), None, ctypes.c_ulong(0))


def oom_kills(path: str = "/proc/vmstat") -> Optional[int]:
    """The kernel's oom_kill count (/proc/vmstat; None if unreadable)."""
    try:
        with open(path) as f:
            return next((int(line.split()[1]) for line in f if line.startswith("oom_kill ")), None)
    except (OSError, ValueError, IndexError):
        return None


def numa_bind_topup(
    node: int,
    need: int,
    *,
    floor: int,
    chunk: int = TOPUP_CHUNK_BYTES,
    margin: int = RECLAIM_MARGIN_BYTES,
    meminfo=node_meminfo,
    marks=None,
    bind=numa_bind,
    thread_bind=bound_thread,
    populate=_populate,
    kills=oom_kills,
    clock=time.monotonic,
) -> dict:
    """The paced pass's top-up on node `node` (TOPUP_CHUNK_BYTES): anonymous chunks bound to the node -- mbind
    (MPOL_BIND) on the chunk (`bind`), else the thread's set_mempolicy(MPOL_BIND) while it faults (`thread_bind`; both
    refused: the side is given up, said) -- faulted in and held until the node gained `need` + `margin` of free memory
    for when they are unmapped (the chunks touched plus its MemFree now, less its MemFree at the start; never more than
    MemFree at the start + need + margin touched), then all unmapped. Before each chunk the node's meminfo is read
    again and the chunk goes only while MemFree + reclaimable page cache (node_reclaimable) - the chunk stays at
    max(floor, the node's high watermark, boost included) or above; a chunk over TOPUP_SLOW_S, or one that fails,
    gives the side up. Returns {node, need_bytes, touched_bytes, chunks, paths {mbind, set_mempolicy}, stop ("done",
    "cap", "line", "slow", "refused", "failed", "skipped"), gave_up, why, line (at a line stop), memfree_before / _min /
    _after, min_mark_bytes (the node's min watermark: direct reclaim runs below it, so MemFree may touch it while the
    chunks are held), reclaimable_before / _after, gained_bytes (MemFree after less before), floor_ok (MemFree after at
    the floor or above), oom_kills (the kernel's count over the top-up; None unknown), s}. `marks`: zone_watermarks."""
    marks = marks or zone_watermarks
    t0 = clock()
    info = meminfo(node)
    free0 = info.get("MemFree")
    out = {
        "node": int(node),
        "need_bytes": int(need),
        "floor_bytes": int(floor),
        "chunk_bytes": int(chunk),
        "touched_bytes": 0,
        "chunks": 0,
        "paths": {"mbind": 0, "set_mempolicy": 0},
        "gave_up": False,
        "memfree_before": free0,
        "memfree_min": free0,
        "reclaimable_before": node_reclaimable(info),
    }
    if free0 is None:
        out.update(stop="skipped", why="no meminfo for the node", s=0.0)
        return out
    k0 = kills()
    page = mmap.PAGESIZE
    goal = int(need) + int(margin)
    size = -(-int(chunk) // page) * page
    maps: List[mmap.mmap] = []
    view = None
    touched = 0
    try:
        while True:
            if touched + info.get("MemFree", 0) - free0 >= goal:
                out["stop"] = "done"
                break
            if touched + size > free0 + goal:  # all a reclaim of `goal` could have needed, faulted
                out["stop"] = "cap"
                break
            line = max(int(floor), _node_mark(marks(node), "high"))
            reclaimable = int(node_reclaimable(info) or 0)
            if info.get("MemFree", 0) + reclaimable - size < line:
                out.update(
                    stop="line",
                    line={
                        "memfree": info.get("MemFree", 0),
                        "line": line,
                        "reclaimable": reclaimable,
                    },
                )
                break
            c0 = clock()
            try:
                m = mmap.mmap(
                    -1,
                    size,
                    flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                )
                maps.append(m)
                view = np.frombuffer(m, dtype=np.uint8)
                base = int(view.ctypes.data)
                if bind(base, size, node):
                    out["paths"]["mbind"] += 1
                    populate(view, base, size)
                else:
                    why = f"mbind MPOL_BIND refused: {os.strerror(ctypes.get_errno() or 0)}"
                    with thread_bind(node) as ok:
                        if not ok:
                            out.update(
                                stop="refused",
                                gave_up=True,
                                why=f"{why}; set_mempolicy MPOL_BIND refused too: "
                                f"{os.strerror(ctypes.get_errno() or 0)}",
                            )
                            break
                        out["paths"]["set_mempolicy"] += 1
                        populate(view, base, size)
            except OSError as exc:
                out.update(
                    stop="failed",
                    gave_up=True,
                    why=f"faulting a chunk in on node {node} failed: {exc}",
                )
                break
            took = clock() - c0
            touched += size
            out["chunks"] += 1
            info = meminfo(node) or info
            out["memfree_min"] = min(out["memfree_min"], info.get("MemFree", out["memfree_min"]))
            if took > TOPUP_SLOW_S:  # the node's direct reclaim struggling: the side given up
                out.update(
                    stop="slow",
                    gave_up=True,
                    why=f"chunk {out['chunks']} took {took:.2f} s, over {TOPUP_SLOW_S:g} s",
                )
                break
    finally:
        view = None  # (the last chunk's view first: an mmap a view holds refuses to close)
        for m in maps:
            with contextlib.suppress(BufferError, ValueError):
                m.close()
        maps.clear()
    after = meminfo(node) or info
    k1 = kills()
    out.update(
        touched_bytes=touched,
        memfree_after=after.get("MemFree"),
        reclaimable_after=node_reclaimable(after),
        min_mark_bytes=_node_mark(marks(node), "min"),
        gained_bytes=None if after.get("MemFree") is None else after["MemFree"] - free0,
        floor_ok=after.get("MemFree") is not None and after["MemFree"] >= int(floor),
        oom_kills=None if k0 is None or k1 is None else k1 - k0,
        s=round(clock() - t0, 3),
    )
    return out


def bind_topup_text(t: Mapping) -> str:
    """A node's bind top-up in a few words (CuMemArena._bind_topup's line, the plan parity line)."""
    plan = t.get("plan_bytes")
    head = f"made {_gib(t.get('made_before_bytes'))} of the plan's {_gib(plan)} GiB after paced" + (
        f", {_gib(t.get('made_after_bytes'))} after the top-up" if t.get("run") else ""
    )
    if t.get("skipped"):
        return f"{head}; not run ({t['skipped']})"
    r = t.get("run") or {}
    text = (
        f"{head}; topped up {_gib(r.get('gained_bytes'))} GiB (asked {_gib(r.get('need_bytes'))}) in "
        f"{r.get('chunks', 0)} chunks of {_gib(r.get('chunk_bytes'))} GiB, {_gib(r.get('touched_bytes'))} GiB "
        f"faulted bound (mbind {(r.get('paths') or {}).get('mbind', 0)}, set_mempolicy "
        f"{(r.get('paths') or {}).get('set_mempolicy', 0)}) in {r.get('s', 0.0):.1f} s, stop {r.get('stop')}"
        + (" (given up: " + str(r.get("why")) + ")" if r.get("gave_up") else "")
    )
    line = r.get("line")
    if line:
        text += (
            f" (MemFree {_gib(line['memfree'])} + reclaimable {_gib(line['reclaimable'])} GiB against the line "
            f"{_gib(line['line'])} GiB)"
        )
    return (
        text
        + f"; MemFree {_gib(r.get('memfree_before'))} -> least {_gib(r.get('memfree_min'))} (min watermark "
        f"{_gib(r.get('min_mark_bytes'))}) -> {_gib(r.get('memfree_after'))} GiB, "
        f"{'at' if r.get('floor_ok') else 'BELOW'} the floor {_gib(r.get('floor_bytes'))}; reclaimable "
        f"{_gib(r.get('reclaimable_before'))} -> {_gib(r.get('reclaimable_after'))} GiB; oom_kill "
        f"{'?' if r.get('oom_kills') is None else r['oom_kills']}"
    )


def thp_settings() -> dict:
    """Transparent huge pages as the kernel has them (/sys/kernel/mm/transparent_hugepage): `enabled` and `defrag`
    (the bracketed choice), each size's `enabled` (multi-size THP, `sizes`), the PMD size, and `compacts`: whether a
    madvised fault compacts for a huge page -- some size enabled for madvised memory and defrag always, madvise or
    defer+madvise."""
    base = "/sys/kernel/mm/transparent_hugepage"

    def choice(path):
        v = _read_value(path)
        if v is None:
            return None
        m = re.search(r"\[([^\]]+)\]", v)
        return m.group(1) if m else v.strip()

    out = {"enabled": choice(base + "/enabled"), "defrag": choice(base + "/defrag"), "sizes": {}}
    with contextlib.suppress(OSError):
        for name in sorted(os.listdir(base)):
            if name.startswith("hugepages-") and name.endswith("kB"):
                out["sizes"][name[len("hugepages-") :]] = choice(
                    os.path.join(base, name, "enabled")
                )
    pmd = _read_value(base + "/hpage_pmd_size")
    out["pmd_bytes"] = int(pmd) if pmd and pmd.isdigit() else None
    on = ("always", "madvise")
    enabled = out["enabled"] in on or any(
        v in on or (v == "inherit" and out["enabled"] in on) for v in out["sizes"].values()
    )
    out["compacts"] = bool(enabled and out["defrag"] in ("always", "madvise", "defer+madvise"))
    return out


def thp_compact_node(
    node: int,
    nbytes: int,
    floor: Optional[int],
    *,
    meminfo=None,
    buddy=None,
    bind=None,
    populate=None,
    thp=None,
) -> dict:
    """NUMA node `node` compacted by the kernel itself, no root needed: anonymous memory bound to it, MADV_HUGEPAGE,
    faulted up to `nbytes` (+ RECLAIM_MARGIN_BYTES) and never below `floor` of its MemFree (_fault_pass), then
    unmapped -- each huge-page fault makes the kernel compact the node for a 2 MiB block where THP's defrag allows
    (thp_settings `compacts`). At the start only (create's `thp_compact`), never while serving. Returns {s,
    touched_bytes, huge_bytes, floor_stop, contiguous_before / _after, memfree_before / _after, thp} or {skipped}."""
    meminfo, buddy = meminfo or node_meminfo, buddy or node_buddy
    settings = (thp or thp_settings)()
    if not settings.get("compacts"):
        return {
            "skipped": f"THP enabled {settings.get('enabled')}, defrag {settings.get('defrag')}: a madvised fault "
            "does not compact here",
            "thp": settings,
        }
    before, free0 = (buddy(node) or {}).get("free_2m_bytes"), meminfo(node).get("MemFree")
    t0 = time.monotonic()
    big = max(RECLAIM_CHUNK_BYTES, 4 * int(settings.get("pmd_bytes") or 0))
    p = _fault_pass(
        node,
        int(nbytes) + RECLAIM_MARGIN_BYTES,
        chunk=big,
        safety=RECLAIM_SAFETY_BYTES,
        meminfo=meminfo,
        bind=bind or numa_bind,
        populate=populate or _populate,
        hugepage=True,
        floor=floor,
    )
    return {
        "s": round(time.monotonic() - t0, 3),
        "touched_bytes": p.get("touched_bytes", 0),
        "huge_bytes": p.get("huge_bytes", 0),
        "floor_stop": bool(p.get("floor_stop")),
        "contiguous_before": before,
        "contiguous_after": (buddy(node) or {}).get("free_2m_bytes"),
        "memfree_before": free0,
        "memfree_after": meminfo(node).get("MemFree"),
        "thp": settings,
        **({"skipped": p["skipped"]} if p.get("skipped") else {}),
    }


def compact_node(node: int) -> dict:
    """Ask the kernel to compact node `node`: /sys/devices/system/node/node<N>/compact, else /proc/sys/vm/
    compact_memory (both root's: EACCES / EPERM / EROFS skip it). {path, s}, or {skipped: why}."""
    why = "no compaction file"
    for path in (
        f"/sys/devices/system/node/node{int(node)}/compact",
        "/proc/sys/vm/compact_memory",
    ):
        t0 = time.monotonic()
        try:
            with open(path, "w") as f:
                f.write("1")
        except OSError as exc:
            why = f"{path}: {exc.strerror or exc}"
            continue
        return {"path": path, "s": round(time.monotonic() - t0, 3)}
    return {"skipped": why}


def numa_reclaim(
    node: int,
    nbytes: int,
    *,
    margin: int = RECLAIM_MARGIN_BYTES,
    chunk: int = RECLAIM_CHUNK_BYTES,
    safety: int = RECLAIM_SAFETY_BYTES,
    meminfo=node_meminfo,
    buddy=None,
    bind=numa_bind,
    populate=_populate,
    compact=compact_node,
    thp=thp_settings,
    by_contiguous: bool = False,
    floor: Optional[int] = None,
    prefer: bool = False,
    landed=None,
    mode: Optional[str] = None,
    marks=None,
    prefer_bind=None,
    clock=time.monotonic,
    sleep=time.sleep,
) -> dict:
    """Make NUMA node `node` able to give cuMemCreate(HOST_NUMA) `nbytes` (+ `margin`): free memory, in blocks of
    2 MiB and more. cuMemCreate reclaims no page cache and compacts nothing (runs ran out with the page
    cache there; a ctx node ran out with 85 GiB free but 4.2 GiB of it in blocks of 2 MiB and more). The
    shortfall is the target less the node's contiguous free memory (buddyinfo, node_buddy; MemFree only where that is
    unknown). Two timed phases, each only when needed:
      reclaim      MemFree itself short of the target: base pages faulted to the target (_fault_pass), which the
                   kernel takes from the page cache once the free pages are gone (so the whole target, not the
                   shortfall: unmapped, it is the node's free memory plus the cache that had to go). With
                   `by_contiguous` -- the pass for the rest of a node after an out-of-memory -- also when MemFree
                   covers the target but its blocks of 2 MiB and more do not, faulted to MemFree + the contiguous
                   shortfall, so that the page cache gives back what the free memory's blocks lack (one run's ctx
                   NUMA 1: 40 GiB free, 2.0 GiB of it in such blocks, 67 GiB of clean cache; the pass, gated on
                   MemFree, reclaimed nothing, compacted 2.0 to 7.4 GiB of blocks, and the node stayed 8 GiB short)
      compaction   the node's contiguous free memory still short: the kernel's compaction file if this process may
                   write it (root's: EACCES skips it), then, if THP compacts for a madvised fault (thp_settings
                   `compacts`), the target faulted as huge pages, each fault compacting the node for one, unmapped
                   as whole huge blocks. If THP cannot compact (defrag never / defer, THP never), the pass says so --
                   `compact_note` -- and does not pretend.
    `floor` (off: None; a floored create's): neither phase faults the node's MemFree below it (_fault_pass).
    `mode` (PASS_MODES; the fit's TRTLLM_KV_POOL_ARENA_FIT_PASS_MODE): the reclaim phase's, _fault_pass's (`marks`,
    `prefer_bind` -- numa_prefer_range's by default --, `clock`, `sleep` its too).
    Returns the pass: node, planned_bytes, needed_bytes (the contiguous shortfall), memfree_ / contiguous_before and
    _after, reclaim {touched_bytes, s, ...}, compaction {sysfs, touched_bytes, huge_bytes, s, ...}, thp, s (and
    floor_bytes with a floor)."""
    t0 = time.monotonic()
    buddy = buddy or node_buddy
    info = meminfo(node)
    contig = (buddy(node) or {}).get("free_2m_bytes")
    out = {
        "node": int(node),
        "planned_bytes": int(nbytes),
        "needed_bytes": 0,
        "memfree_before": info.get("MemFree"),
        "contiguous_before": contig,
        "memfree_after": info.get("MemFree"),
        "contiguous_after": contig,
        "reclaim": None,
        "compaction": None,
        "touched_bytes": 0,
        "s": 0.0,
    }
    if floor is not None:
        out["floor_bytes"] = int(floor)
    if prefer:
        out["prefer"] = True
    if mode is not None:
        out["mode"] = mode
    if "MemFree" not in info:
        out["skipped"] = "no meminfo for the node"
        return out
    target = int(nbytes) + int(margin)
    have = contig if contig is not None else info["MemFree"]
    out["needed_bytes"] = max(0, target - have)
    if not out["needed_bytes"]:
        return out
    preferred = prefer_bind or (
        lambda address, length, n: bool(numa_prefer_range(address, length, n))
    )
    if (
        prefer or mode in ("prefer", "paced")
    ) and bind is numa_bind:  # the chunks preferred to the node, never bound
        bind = preferred
    pass_args = dict(
        chunk=chunk,
        safety=safety,
        meminfo=meminfo,
        bind=bind,
        populate=populate,
        floor=floor,
        prefer=prefer,
        landed=landed,
    )
    if mode is not None:
        pass_args.update(mode=mode, marks=marks, prefer_bind=preferred, clock=clock, sleep=sleep)
    fault = max(target, info["MemFree"] + out["needed_bytes"]) if by_contiguous else target
    if by_contiguous:
        out["by_contiguous"] = True
    if info["MemFree"] < fault:
        out["reclaim"] = _fault_pass(node, fault, hugepage=False, **pass_args)
        for k in (
            "mode",
            "marks",
            "prefer_bind",
            "clock",
            "sleep",
        ):  # (the compaction phase: as before)
            pass_args.pop(k, None)
        out["touched_bytes"] += out["reclaim"]["touched_bytes"]
    contig = (buddy(node) or {}).get("free_2m_bytes")
    if contig is not None and contig < target:
        t1 = time.monotonic()
        settings = thp()
        c = {"sysfs": compact(node), "thp": settings}
        contig = (buddy(node) or {}).get("free_2m_bytes")
        if contig is not None and contig < target:
            if settings.get("compacts"):
                big = max(int(chunk), 4 * int(settings.get("pmd_bytes") or 0))
                c.update(_fault_pass(node, target, hugepage=True, **dict(pass_args, chunk=big)))
                out["touched_bytes"] += c["touched_bytes"]
            else:
                c["compact_note"] = (
                    f"THP enabled {settings.get('enabled')} (sizes {settings.get('sizes')}), defrag "
                    f"{settings.get('defrag')}: a madvised fault does not compact here -- node {node} "
                    "stays fragmented"
                )
        c["s"] = round(time.monotonic() - t1, 3)
        out["compaction"] = c
    after = meminfo(node)
    out["memfree_after"] = after.get("MemFree", out["memfree_after"])
    out["contiguous_after"] = (buddy(node) or {}).get("free_2m_bytes")
    out["s"] = round(time.monotonic() - t0, 3)
    return out


def memlock_limit() -> Tuple[Optional[int], Optional[int]]:
    """RLIMIT_MEMLOCK (soft, hard) of this process, bytes, None for unlimited (or unknown)."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    except (OSError, ValueError):
        return None, None
    inf = resource.RLIM_INFINITY
    return (None if soft == inf else int(soft)), (None if hard == inf else int(hard))


def _kib_file(path: str) -> Dict[str, int]:
    """The "Key: 123 kB" lines of a /proc or /sys file, bytes ({} if unreadable); "Node 0 Key:" gives "Key"."""
    out: Dict[str, int] = {}
    try:
        with open(path) as f:
            for line in f:
                key, _, rest = line.partition(":")
                parts = rest.split()
                if key.strip() and parts and parts[0].isdigit():
                    out[key.split()[-1]] = int(parts[0]) * (1024 if parts[1:2] == ["kB"] else 1)
    except OSError:
        return {}
    return out


def node_buddy(node: int) -> dict:
    """/proc/buddyinfo of a node: free blocks per order and zone, the free bytes in blocks of 2 MiB and more (what a
    large pinned allocation can take without compaction), the largest order with a free block ({} if unreadable)."""
    zones: Dict[str, List[int]] = {}
    try:
        with open("/proc/buddyinfo") as f:
            for line in f:
                head, _, rest = line.partition("zone")
                if head.replace(" ", "") == f"Node{int(node)},":
                    parts = rest.split()
                    zones[parts[0]] = [int(x) for x in parts[1:]]
    except (OSError, ValueError, IndexError):
        return {}
    if not zones:
        return {}
    page = mmap.PAGESIZE
    big = max(0, ((2 << 20) // page).bit_length() - 1)
    blocks = [(o, c) for counts in zones.values() for o, c in enumerate(counts)]
    return {
        "zones": zones,
        "page_bytes": page,
        "free_bytes": sum(c * (page << o) for o, c in blocks),
        "free_2m_bytes": sum(c * (page << o) for o, c in blocks if o >= big),
        "max_order": max((o for o, c in blocks if c), default=-1),
    }


def watermark_boost_factor(path: str = "/proc/sys/vm/watermark_boost_factor") -> Optional[int]:
    """vm.watermark_boost_factor (None if unreadable): a zone's boost goes up to its high watermark x it / 10000."""
    value = _read_value(path)
    return int(value) if value and value.strip().isdigit() else None


def boost_ceiling(marks: Mapping[str, Mapping[str, int]], factor: Optional[int]) -> Optional[dict]:
    """A node's watermarks at their most boosted, bytes, from zoneinfo's (which include today's boost): the boost can
    reach the unboosted high x factor / 10000 (the kernel's boost_watermark); None without the factor."""
    if factor is None or not marks:
        return None
    high = sum(int(w.get("high", 0)) for w in marks.values())
    boost = sum(int(w.get("boost", 0)) for w in marks.values())
    top = (high - boost) * int(factor) // 10000
    return {
        "boost_max": top,
        "high_max": high - boost + top,
        "min_max": sum(int(w.get("min", 0)) for w in marks.values()) - boost + top,
    }


def zone_watermarks(node: int, path: str = "/proc/zoneinfo") -> Dict[str, Dict[str, int]]:
    """Every zone of NUMA node `node` with pages ({zone: {free, min, low, high, boost}}, bytes; {} if unreadable): the
    kernel reclaims page cache for an allocation only once the zone's free pages fall to these (kswapd below low,
    direct reclaim below min) -- a floored reclaim pass above them reclaims next to nothing."""
    page = mmap.PAGESIZE
    out: Dict[str, Dict[str, int]] = {}
    zone = None
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("Node "):
                    head = line.replace(",", " ").split()
                    zone = (
                        head[3]
                        if len(head) >= 4 and head[1] == str(int(node)) and head[2] == "zone"
                        else None
                    )
                    continue
                if zone is None:
                    continue
                parts = line.split()
                if (
                    len(parts) == 2
                    and parts[1].isdigit()
                    and parts[0] in ("min", "low", "high", "boost")
                ):
                    out.setdefault(zone, {})[parts[0]] = int(parts[1]) * page
                elif (
                    len(parts) >= 3
                    and parts[0] == "pages"
                    and parts[1] == "free"
                    and parts[2].isdigit()
                ):
                    out.setdefault(zone, {})["free"] = int(parts[2]) * page
    except OSError:
        return {}
    return {z: w for z, w in out.items() if w.get("high")}


def _read_value(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def cgroup_memory(levels: int = 4) -> List[dict]:
    """This process's memory cgroup and its parents, nearest first: path, limit (v2 memory.max, v1 limit_in_bytes),
    usage (memory.current / usage_in_bytes) and memory.stat's anon / file / shmem / unevictable (v1: rss / cache /
    shmem / unevictable)."""
    try:
        with open("/proc/self/cgroup") as f:
            lines = f.read().splitlines()
    except OSError:
        return []
    v2 = next((ln.split(":", 2)[2] for ln in lines if ln.startswith("0::")), None)
    v1 = next((ln.split(":", 2)[2] for ln in lines if ":memory:" in ln), None)
    base, path = ("/sys/fs/cgroup", v2) if v2 is not None else ("/sys/fs/cgroup/memory", v1)
    if path is None:
        return []
    names = (
        ("memory.max", "memory.current", ("anon", "file", "shmem", "unevictable"))
        if v2 is not None
        else (
            "memory.limit_in_bytes",
            "memory.usage_in_bytes",
            ("rss", "cache", "shmem", "unevictable"),
        )
    )
    out = []
    for _ in range(int(levels)):
        d = base + path
        stat = {}
        for line in (_read_value(d + "/memory.stat") or "").splitlines():
            key, _, value = line.partition(" ")
            if key in names[2] and value.strip().isdigit():
                stat[key] = int(value)
        out.append(
            {
                "path": path,
                "max": _read_value(d + "/" + names[0]),
                "current": _read_value(d + "/" + names[1]),
                "stat": stat,
            }
        )
        if path in ("/", ""):
            break
        path = os.path.dirname(path.rstrip("/")) or "/"
    return out


def proc_memory(pid: int) -> Dict[str, Optional[int]]:
    """A process's VmRSS, VmLck, VmPin, RssAnon and RssShmem, bytes (/proc/<pid>/status; {} if it is gone)."""
    st = _kib_file(f"/proc/{int(pid)}/status")
    return {k: st.get(k) for k in ("VmRSS", "VmLck", "VmPin", "RssAnon", "RssShmem")} if st else {}


def memory_facts(nodes: Sequence[int], pids: Sequence[int] = ()) -> dict:
    """What host memory looks like now, to tell a node out of memory for cuMemCreate apart: page cache (the nodes'
    MemFree and clean cache), fragmentation (their free bytes in blocks of 2 MiB and more), a limit (the cgroup's
    and RLIMIT_MEMLOCK), memory taken since the plan (the system's meminfo, `pids`' resident and pinned memory)."""
    sysm = _kib_file("/proc/meminfo")
    out = {
        "t": round(time.time(), 3),
        "system": {
            k: sysm.get(k)
            for k in ("MemFree", "MemAvailable", "Cached", "Mlocked", "Unevictable", "Shmem")
        },
        "nodes": {},
        "cgroup": cgroup_memory(),
        "rlimit_memlock": memlock_limit(),
        "thp": thp_settings(),
        "processes": {str(int(p)): proc_memory(p) for p in pids if p is not None},
    }
    for n in nodes:
        info, buddy = node_meminfo(n), node_buddy(n)
        out["nodes"][str(int(n))] = {
            "MemFree": info.get("MemFree"),
            "clean_cache": node_clean_cache(info) if info else None,
            **{
                k: info.get(k)
                for k in ("FilePages", "AnonPages", "Shmem", "Mlocked", "Unevictable")
            },
            **{k: buddy.get(k) for k in ("free_2m_bytes", "max_order", "zones")},
        }
    return out


def oom_facts(node: int) -> str:
    """A node out of memory for cuMemCreate in a few words: MemFree, its blocks of 2 MiB and more, the clean cache,
    the nearest cgroup limit and usage, RLIMIT_MEMLOCK."""
    f = memory_facts([node])
    n = f["nodes"].get(str(int(node)), {})
    gib = lambda b: "?" if b is None else f"{b / (1 << 30):.1f} GiB"  # noqa: E731
    cg = next(
        (c for c in f["cgroup"] if c.get("max") not in (None, "max")), (f["cgroup"] or [{}])[0]
    )
    soft, hard = f["rlimit_memlock"]
    return (
        f"node {node} MemFree {gib(n.get('MemFree'))} ({gib(n.get('free_2m_bytes'))} in blocks >= 2 MiB, largest "
        f"order {n.get('max_order')}), clean page cache {gib(n.get('clean_cache'))}; cgroup {cg.get('path')} "
        f"limit {cg.get('max')} usage {cg.get('current')}; RLIMIT_MEMLOCK soft "
        f"{'unlimited' if soft is None else gib(soft)}, hard {'unlimited' if hard is None else gib(hard)}"
    )


#: fit_to_contiguous: what a node's free memory in blocks of 2 MiB and more keeps beyond the segments it is to take
#: (cuMemCreate's own allocations, the blocks a create splits).
FIT_SLACK_BYTES = 2 << 30


def fit_room_bytes(
    free: Optional[int], contig: Optional[int], floor: Optional[int]
) -> Optional[int]:
    """A node's room by fit_to_contiguous's rule, bytes: min(its MemFree less its floor, its free memory in blocks of
    2 MiB and more less FIT_SLACK_BYTES), each limit only where known (None: neither)."""
    limits = []
    if free is not None and floor is not None:
        limits.append(int(free) - int(floor))
    if contig is not None:
        limits.append(int(contig) - FIT_SLACK_BYTES)
    return min(limits) if limits else None


def fit_to_contiguous(
    counts: Mapping[int, int],
    segment_bytes: int,
    floors: Mapping[int, Optional[int]],
    rooms: Mapping[int, Mapping],
    *,
    passes: Optional[Mapping[int, Sequence[Mapping]]] = None,
    compacted: Optional[Mapping[int, Mapping]] = None,
    before: Optional[Mapping[int, Mapping]] = None,
) -> dict:
    """The plan (`counts`: segments per NUMA node) fitted to every node's room after its reclaim pass (CuMemArena
    .create `fit`): a node can take min(its free memory in blocks of 2 MiB and more less FIT_SLACK_BYTES, its MemFree
    less its floor) in whole segments (`rooms[n]`: memfree, contiguous -- None where unknown, then that limit is not
    applied); it asks min(its plan, that); what the nodes short of their plan cannot take is moved to the nodes with
    room left, the most room first; what fits nowhere is `unplaced_segments`. Returns {planned_segments, nodes: {n:
    plan_segments, memfree_bytes, contiguous_bytes, floor_bytes, room_segments, ask_segments, moved_out_segments,
    moved_in_segments, memfree_before_reclaim_bytes, memfree_after_reclaim_bytes, contiguous_before_bytes,
    watermarks_before / watermarks (`before`: the rooms before the passes), compaction}, unplaced_segments}."""
    seg = int(segment_bytes)
    nodes: Dict[int, dict] = {}
    for n, c in counts.items():
        free, contig = rooms[n].get("memfree"), rooms[n].get("contiguous")
        limit = fit_room_bytes(free, contig, floors.get(n))
        room = int(c) if limit is None else max(0, limit // seg)
        first = (passes or {}).get(n) or [{}]
        nodes[n] = {
            "plan_segments": int(c),
            "memfree_bytes": free,
            "contiguous_bytes": contig,
            "floor_bytes": floors.get(n),
            "room_segments": room,
            "ask_segments": min(int(c), room),
            "moved_out_segments": max(0, int(c) - room),
            "moved_in_segments": 0,
            "memfree_before_reclaim_bytes": first[0].get("memfree_before"),
            "memfree_after_reclaim_bytes": first[0].get("memfree_after"),
            "watermarks": dict(rooms[n].get("watermarks") or {}),
            "memfree_raw_bytes": rooms[n].get("memfree_raw", free),
            "watermarks_before": dict(((before or {}).get(n) or {}).get("watermarks") or {}),
            "reclaimable_before_bytes": ((before or {}).get(n) or {}).get("reclaimable"),
            "reclaimable_bytes": rooms[n].get("reclaimable"),
            "contiguous_before_bytes": ((before or {}).get(n) or {}).get("contiguous"),
            "compaction": dict((compacted or {}).get(n) or {}),
        }
    left = sum(r["moved_out_segments"] for r in nodes.values())
    for n in sorted(nodes, key=lambda k: -(nodes[k]["room_segments"] - nodes[k]["ask_segments"])):
        give = min(left, nodes[n]["room_segments"] - nodes[n]["ask_segments"])
        if give > 0:
            nodes[n]["ask_segments"] += give
            nodes[n]["moved_in_segments"] = give
            left -= give
    return {
        "planned_segments": sum(int(c) for c in counts.values()),
        "nodes": nodes,
        "unplaced_segments": left,
    }


def reclaim_node(
    node: int,
    nbytes: int,
    *,
    reclaim=None,
    by_contiguous: bool = False,
    floor: Optional[int] = None,
    prefer: bool = False,
    mode: Optional[str] = None,
) -> dict:
    """Before cuMemCreate(HOST_NUMA) asks node `node` for `nbytes`: numa_reclaim (reclaim, then compaction, each only
    when needed), with memory_facts of the node before and after. No page-cache drop of the checkpoint: it does nothing
    while the engines map its files (measured: 140 files advised, MemFree unchanged) -- mover.checkpoint_drop_note says
    so. `by_contiguous`: numa_reclaim's, for the pass after an out-of-memory; `floor` its too. Returns numa_reclaim's
    pass with `facts` {before, after}."""
    before = memory_facts([node])
    p = (
        reclaim(node, nbytes)
        if reclaim is not None
        else numa_reclaim(
            node, nbytes, by_contiguous=by_contiguous, floor=floor, prefer=prefer, mode=mode
        )
    )
    return dict(p, facts={"before": before, "after": memory_facts([node])})


def passes_text(passes: Sequence[Mapping]) -> str:
    """A node's reclaim passes in a few words: free and contiguous memory before -> after, each phase's GiB and s."""
    gib = lambda b: "?" if b is None else f"{b / (1 << 30):.1f}"  # noqa: E731
    out = []
    for p in passes:
        r, c = p.get("reclaim") or {}, p.get("compaction") or {}
        out.append(
            f"MemFree {gib(p.get('memfree_before'))} -> {gib(p.get('memfree_after'))} GiB, >= 2 MiB "
            f"{gib(p.get('contiguous_before'))} -> {gib(p.get('contiguous_after'))} GiB, reclaim "
            f"{gib(r.get('touched_bytes', 0))} GiB {r.get('s', 0):.1f} s, compaction "
            f"{gib(c.get('touched_bytes', 0))} GiB {c.get('s', 0):.1f} s"
            + (f", the reclaim's pages landed on {r['landed']} (pages)" if r.get("landed") else "")
            + (_mode_text(r, gib) if r.get("mode") else "")
            + (f" ({c['compact_note']})" if c.get("compact_note") else "")
        )
    return "; ".join(out)


def _mode_text(r: Mapping, gib) -> str:
    """A pass mode's own words (passes_text): paced waits; bind's stop and its line's numbers."""
    out = f", mode {r['mode']}"
    w = r.get("waits")
    if w:
        out += (
            f" (waited before {w['chunks']} chunks, {w['s']:.1f} s, {w['stalls']} stalls"
            + (", gave up" if w.get("gave_up") else "")
            + ")"
        )
    if r.get("stop"):
        out += f", stop {r['stop']}"
        if r["stop"] == "slow":
            out += f" after {gib(r.get('slow_after_bytes'))} GiB (the rest preferred)"
        line = r.get("line")
        if line:
            out += (
                f" (MemFree {gib(line['memfree'])} + reclaimable {gib(line['reclaimable'])} GiB against the line "
                f"{gib(line['line'])} GiB)"
            )
    return out


def extra_pass_report(
    passes: Sequence[Mapping], oom_after: Optional[int], made: int
) -> Optional[dict]:
    """The pass after a node's first out-of-memory in four numbers (None without one): the GiB its reclaim and its
    compaction phases faulted, its seconds, and the segments made after it -- whether the page cache it reclaimed
    came back in blocks of 2 MiB and more shows as segments gained."""
    if oom_after is None or len(passes) < 2:
        return None
    p, gib = passes[1], float(1 << 30)
    return {
        "reclaim_gib": round((p.get("reclaim") or {}).get("touched_bytes", 0) / gib, 1),
        "compact_gib": round((p.get("compaction") or {}).get("touched_bytes", 0) / gib, 1),
        "seconds": round(float(p.get("s", 0.0)), 3),
        "segments_gained": int(made) - int(oom_after),
    }


def made_row(planned_bytes: int, created_bytes: int, passes: Sequence[Mapping]) -> dict:
    """A node's line of an arena's `made`: what it was asked, what it holds, the share, shrunk, its reclaim passes."""
    planned, created = int(planned_bytes), int(created_bytes)
    return {
        "planned_bytes": planned,
        "created_bytes": created,
        "created_share": round(created / planned, 4) if planned else 0.0,
        "shrunk": created < planned,
        "reclaim": [dict(p) for p in passes],
    }


@contextlib.contextmanager
def preferred_node(node: int):
    """The calling thread allocates preferably on `node` inside the block (set_mempolicy; restored after)."""
    ok = (
        _syscall(
            "set_mempolicy", ctypes.c_int(MPOL_PREFERRED), _nodemask(node), ctypes.c_ulong(256 + 1)
        )
        == 0
    )
    try:
        yield ok
    finally:
        if ok:
            _syscall("set_mempolicy", ctypes.c_int(MPOL_DEFAULT), None, ctypes.c_ulong(0))


def page_nodes(address: int, length: int, samples: int = 16) -> Dict[int, int]:
    """NUMA node -> how many of `samples` pages spread over the range sit there (move_pages query; -errno if not)."""
    page = mmap.PAGESIZE
    first = int(address) - int(address) % page
    count = max(1, min(samples, int(length) // page))
    step = max(page, (int(length) // count) // page * page)
    pages = (ctypes.c_void_p * count)(*[first + i * step for i in range(count)])
    status = (ctypes.c_int * count)()
    if (
        _syscall(
            "move_pages",
            ctypes.c_int(0),
            ctypes.c_ulong(count),
            pages,
            None,
            status,
            ctypes.c_int(0),
        )
        != 0
    ):
        return {}
    out: Dict[int, int] = {}
    for v in status:
        out[int(v)] = out.get(int(v), 0) + 1
    return out


def node_cpus(node: int) -> List[int]:
    """The CPUs of NUMA node `node` (sysfs cpulist), [] if unknown."""
    try:
        with open(f"/sys/devices/system/node/node{int(node)}/cpulist") as f:
            text = f.read().strip()
    except OSError:
        return []
    cpus: List[int] = []
    for part in filter(None, text.split(",")):
        lo, _, hi = part.partition("-")
        cpus += list(range(int(lo), int(hi or lo) + 1))
    return cpus


def allow_readers() -> bool:
    """Let processes of this user read and write this process's memory with process_vm_readv / writev (Yama
    ptrace_scope 1 allows only descendants otherwise). Always PR_SET_PTRACER_ANY, never one pid: a process has one
    ptracer exception, and Open MPI may already have set ANY -- naming a pid would revoke that."""
    return _libc.prctl(PR_SET_PTRACER, ctypes.c_ulong(PR_SET_PTRACER_ANY), 0, 0, 0) == 0


class _IoVec(ctypes.Structure):
    _fields_ = [("base", ctypes.c_void_p), ("len", ctypes.c_size_t)]


for _name in ("process_vm_readv", "process_vm_writev"):
    getattr(_libc, _name).restype = ctypes.c_ssize_t
    getattr(_libc, _name).argtypes = [
        ctypes.c_int,
        ctypes.POINTER(_IoVec),
        ctypes.c_ulong,
        ctypes.POINTER(_IoVec),
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]


def _vm_copy(write: bool, pid: int, local: int, remote: int, nbytes: int) -> None:
    """One kernel copy between `local` here and `remote` in process `pid` (the GIL released); OSError if short."""
    fn = _libc.process_vm_writev if write else _libc.process_vm_readv
    done = 0
    while done < nbytes:
        here = _IoVec(int(local) + done, int(nbytes) - done)
        there = _IoVec(int(remote) + done, int(nbytes) - done)
        got = fn(int(pid), ctypes.byref(here), 1, ctypes.byref(there), 1, 0)
        if got <= 0:
            err = ctypes.get_errno()
            raise OSError(
                err,
                f"process_vm_{'writev' if write else 'readv'} pid {pid} at {int(remote) + done:#x}: "
                f"{os.strerror(err)}",
            )
        done += int(got)


class _AnonMapping:
    """A host ring for one node: anonymous, private to this process, NUMA
    preferred before the first touch, transparent huge pages where the kernel gives them, excluded from children,
    pre-faulted and mlocked here, at start-up, never later."""

    def __init__(
        self,
        nbytes: int,
        numa: Optional[int],
        *,
        huge: bool = True,
        lock: bool = True,
        populate: bool = True,
    ):
        self.map_bytes = -(-int(nbytes) // mmap.PAGESIZE) * mmap.PAGESIZE
        self._map = mmap.mmap(
            -1,
            self.map_bytes,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        self._view = np.frombuffer(self._map, dtype=np.uint8)
        self.base = int(self._view.ctypes.data)
        base = ctypes.c_void_p(self.base)
        self.numa_bound = bool(
            numa is not None and numa >= 0 and numa_prefer(self.base, self.map_bytes, numa)
        )
        self.huge = bool(huge) and _libc.madvise(base, self.map_bytes, MADV_HUGEPAGE) == 0
        _libc.madvise(base, self.map_bytes, MADV_DONTFORK)
        if populate and _libc.madvise(base, self.map_bytes, MADV_POPULATE_WRITE) != 0:
            err = ctypes.get_errno()
            if (
                err != errno.EINVAL
            ):  # the memory is not there: say so, never shrink or wait for the OOM killer
                self._view = None
                self._map.close()
                raise ArenaError(
                    f"pre-faulting {self.map_bytes / (1 << 30):.1f} GiB on NUMA {numa} failed: "
                    f"{os.strerror(err)} (an arena is allocated whole or not at all)"
                )
            self._view[:: mmap.PAGESIZE] = (
                0  # a kernel without MADV_POPULATE_WRITE (< 5.14): touch every page
            )
        self.locked = bool(lock) and _libc.mlock(base, self.map_bytes) == 0

    def close(self) -> None:
        self._view = None
        try:
            self._map.close()
        except (BufferError, ValueError):
            pass  # a view still alive: the mapping goes with the process


class _PrivateArena(HostArena):
    """Memory private to the process that allocated it: CPU access there; other processes of this machine reach it
    with process_vm_readv / writev (`export` gives pid and addresses; `import_export` a ProcessArenaView)."""

    def export(self) -> dict:
        if not self.owner:
            raise ArenaError(f"only the owner exports a {self.kind} arena")
        return {
            "kind": self.kind,
            "machine": self.machine,
            "pid": os.getpid(),
            "segment_bytes": self.segment_bytes,
            "grain_bytes": GRAIN_BYTES,
            "readers": self.readers_allowed,
            "numa": {
                str(n): [[b, self.segment_bytes] for b in bases] for n, bases in self._bases.items()
            },
            "forward": {str(n): list(v) for n, v in self._forward.items()},
        }

    readers_allowed = False

    def allow_readers(self) -> bool:
        """Open this process to process_vm_readv / writev of this user's processes (before exporting)."""
        self.readers_allowed = allow_readers()
        return self.readers_allowed

    def selftest_copier(self) -> Tuple[Optional[CopyFn], int]:
        return (
            None,
            0,
        )  # no copy engine reaches it here unless the caller registered it and passes `copy`


class AnonArena(_PrivateArena):
    """Option 3 (the fallback): one anonymous private mapping per node, cut into segments (see `_AnonMapping`)."""

    kind = "anon"

    def __init__(self, machine: str, segment_bytes: int):
        super().__init__(machine, segment_bytes, owner=True, cpu_access=True, device_access=False)
        self._maps: List[_AnonMapping] = []

    @classmethod
    def create(
        cls,
        machine: str,
        numa_bytes: Mapping[int, int],
        *,
        segment_bytes: int = SEGMENT_BYTES,
        huge: bool = True,
        lock: bool = True,
        populate: bool = True,
    ) -> "AnonArena":
        arena = cls(machine, segment_bytes)
        try:
            for numa, nbytes in sorted((int(k), int(v)) for k, v in numa_bytes.items()):
                count = nbytes // segment_bytes
                if count <= 0:
                    raise ArenaError(
                        f"NUMA {numa}: {nbytes} B is less than one {segment_bytes} B segment"
                    )
                m = _AnonMapping(
                    count * segment_bytes, numa, huge=huge, lock=lock, populate=populate
                )
                arena._maps.append(m)
                arena._bases[numa] = [m.base + s * segment_bytes for s in range(count)]
                arena._forward[numa] = [-1] * count
        except BaseException:
            arena.close()
            raise
        return arena

    def close(self) -> None:
        for m in self._maps:
            m.close()
        self._maps = []
        super().close()

    def describe(self) -> dict:
        out = super().describe()
        out.update(
            numa_preferred=[m.numa_bound for m in self._maps],
            huge=[m.huge for m in self._maps],
            locked=[m.locked for m in self._maps],
            pages_on={n: page_nodes(b[0], self.nbytes(n)) for n, b in self._bases.items()},
        )
        return out


def _mooncake_engine(hostname: str, metadata_server: str, protocol: str, device_name: str):
    from mooncake.engine import TransferEngine  # public Python API, imported only for this backend

    engine = TransferEngine()
    status = engine.initialize(hostname, metadata_server, protocol, device_name)
    if status != 0:
        raise ArenaError(
            f"Mooncake TransferEngine.initialize({hostname!r}, {metadata_server!r}, {protocol!r}) "
            f"returned {status}"
        )
    return engine


class MooncakeArena(_PrivateArena):
    """Mooncake as the host allocator (see the module doc): one `allocate_managed_buffer` per segment."""

    kind = "mooncake"

    def __init__(self, machine: str, segment_bytes: int, engine, segment_name: str):
        super().__init__(machine, segment_bytes, owner=True, cpu_access=True, device_access=False)
        self._engine = engine
        self.segment_name = segment_name
        self._buffers: List[Tuple[int, int]] = []
        self.numa_policy: List[bool] = []

    @classmethod
    def create(
        cls,
        machine: str,
        numa_bytes: Mapping[int, int],
        *,
        segment_bytes: int = SEGMENT_BYTES,
        engine=None,
        hostname: str = "",
        protocol: str = "rdma",
        device_name: str = "",
        metadata_server: str = "P2PHANDSHAKE",
        populate: bool = True,
    ) -> "MooncakeArena":
        limit = os.environ.get("MC_MAX_MR_SIZE", "").strip()
        if limit and int(limit) > MOONCAKE_MAX_MR_BYTES:
            raise ArenaError(
                f"MC_MAX_MR_SIZE={limit}: above {MOONCAKE_MAX_MR_BYTES} B a registration wraps past 2^32 "
                "bytes"
            )
        os.environ.setdefault(
            "MC_MAX_MR_SIZE", str(MOONCAKE_MAX_MR_BYTES)
        )  # read by the engine at registration
        hostname = hostname or socket.gethostname()
        te = (
            engine
            if engine is not None
            else _mooncake_engine(hostname, metadata_server, protocol, device_name)
        )
        arena = cls(machine, segment_bytes, te, f"{hostname}:{te.get_rpc_port()}")
        try:
            for numa, nbytes in sorted((int(k), int(v)) for k, v in numa_bytes.items()):
                count = nbytes // segment_bytes
                if count <= 0:
                    raise ArenaError(
                        f"NUMA {numa}: {nbytes} B is less than one {segment_bytes} B segment"
                    )
                bases = []
                for _ in range(count):
                    # A registration pins (and so first-touches) the pages on the calling thread: prefer the node.
                    with preferred_node(numa) as ok:
                        address = int(te.allocate_managed_buffer(segment_bytes))
                    if not address:
                        raise ArenaError(
                            f"Mooncake allocate_managed_buffer({segment_bytes}) failed on NUMA {numa}"
                        )
                    arena._buffers.append((address, segment_bytes))
                    ok = (
                        numa_prefer(address, segment_bytes, numa) or ok
                    )  # pages not touched yet (TCP) follow it
                    arena.numa_policy.append(bool(ok))
                    _libc.madvise(ctypes.c_void_p(address), segment_bytes, MADV_DONTFORK)
                    if populate:
                        _libc.madvise(ctypes.c_void_p(address), segment_bytes, MADV_POPULATE_WRITE)
                    bases.append(address)
                arena._bases[numa] = bases
                arena._forward[numa] = [-1] * count
        except BaseException:
            arena.close()
            raise
        return arena

    def export(self) -> dict:
        out = super().export()
        out["segment_name"] = (
            self.segment_name
        )  # what another machine's transfer engine opens (network path)
        return out

    def close(self) -> None:
        for address, nbytes in reversed(self._buffers):
            with contextlib.suppress(Exception):
                self._engine.free_managed_buffer(address, nbytes)
        self._buffers = []
        super().close()

    def describe(self) -> dict:
        out = super().describe()
        out.update(
            segment_name=self.segment_name,
            numa_policy=self.numa_policy,
            mc_max_mr_size=os.environ.get("MC_MAX_MR_SIZE"),
            pages_on={n: page_nodes(b[0], self.segment_bytes) for n, b in self._bases.items()},
        )
        return out


class ProcessArenaView(HostArena):
    """A private arena (anon / mooncake) of another process of this machine: not mapped here; its bytes are read and
    written with process_vm_readv / writev into and out of buffers of this process."""

    def __init__(self, export: dict):
        super().__init__(
            export["machine"],
            int(export["segment_bytes"]),
            owner=False,
            cpu_access=False,
            device_access=False,
        )
        self.kind = str(export["kind"])
        self.pid = int(export["pid"])
        for key, rows in export["numa"].items():
            self._bases[int(key)] = [int(b) for b, _ in rows]
        for key, row in export.get("forward", {}).items():
            self._forward[int(key)] = [int(v) for v in row]

    def peer_address(self, grains: Grains) -> int:
        """Where the run is in the owner's address space."""
        return self._resolve(grains)

    def read(self, grains: Grains, local: int, nbytes: Optional[int] = None) -> None:
        """Copy the run (or its first `nbytes`) into `local`, an address of this process."""
        _vm_copy(
            False,
            self.pid,
            local,
            self._resolve(grains),
            grains.count * GRAIN_BYTES if nbytes is None else int(nbytes),
        )

    def write(self, grains: Grains, local: int, nbytes: Optional[int] = None) -> None:
        """Copy `local` (the run's bytes, or its first `nbytes`) into the run."""
        _vm_copy(
            True,
            self.pid,
            local,
            self._resolve(grains),
            grains.count * GRAIN_BYTES if nbytes is None else int(nbytes),
        )

    def export(self) -> dict:
        raise ArenaError("a view is not exported; its owner exports the arena")


# ---------------------------------------------------------------------------------------------------------------
# factories


def allocate_slice(
    machine: str, numa: int, nbytes: int, *, device: int, segment_bytes: int, driver=None
) -> CuMemArena:
    """An engine's slice of its machine's arena (the mover's `slice` request): `nbytes` in whole segments on host NUMA
    node `numa`, created in `device`'s context -- the engine's GPU, its forwarding card -- with FABRIC + POSIX FD
    handles, exported to the mover, which assembles every engine's slice into the machine arena
    (CuMemArena.assemble). Mapped for `device` only: the engine maps the whole arena from the mover's export."""
    return CuMemArena.create(
        machine,
        {int(numa): int(nbytes)},
        devices_by_numa={int(numa): [int(device)]},
        segment_bytes=int(segment_bytes),
        driver=driver,
        cpu_access=False,
        device_access=True,
    )


def create_arena(
    machine: str, numa_bytes: Mapping[int, int], *, kind: Optional[str] = None, **options
) -> HostArena:
    """This machine's arena, `kind` (default `settings().arena`: cumem | anon | mooncake). `options` go to the
    backend's `create` (cumem: devices_by_numa, driver; mooncake: engine, hostname, protocol, device_name)."""
    if kind is None:
        from . import settings

        kind = settings().arena
    backends = {"cumem": CuMemArena, "anon": AnonArena, "mooncake": MooncakeArena}
    if kind not in backends:
        raise ArenaError(f"host arena {kind!r}: one of {sorted(backends)}")
    return backends[kind].create(machine, numa_bytes, **options)


def import_export(export: dict, **options) -> HostArena:
    """Another process's arena from its `export()`: a cuMem arena is mapped here (`CuMemArena.import_export`
    options: handle, device, cpu_access, driver); a private one comes back as a ProcessArenaView."""
    kind = export.get("kind")
    if kind == CuMemArena.kind:
        return CuMemArena.import_export(export, **options)
    if kind == CuMemDeviceArena.kind:
        options.pop("handle", None)  # FABRIC only
        return CuMemDeviceArena.import_export(export, **options)
    if kind in (AnonArena.kind, MooncakeArena.kind):
        return ProcessArenaView(export)
    raise ArenaError(f"unknown arena export kind {kind!r}")
