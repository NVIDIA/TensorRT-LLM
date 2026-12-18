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
"""Stand-ins for the data-plane tests of the unified KV pool (kv_pool/arena.py, remote.py, mover.py): the CUDA
driver of the cuMem arena, Mooncake's transfer engine, and a copy stream that runs its copies only when an event
after them is waited for. Not a test module (no test_ prefix); the tests import it from their own directory."""

import ctypes
import importlib
import importlib.abc
import importlib.machinery
import itertools
import os
import sys
import threading
from typing import Dict, List, Optional, Tuple

PKG = "tensorrt_llm._torch.pyexecutor.kv_pool"


class _PoolFiles(importlib.abc.MetaPathFinder):
    """Finds the kv_pool package and its modules in the tree's files, ahead of any finder that would hand out a
    stand-in for them (the local CPU harness stands in for every tensorrt_llm module outside its allow-list)."""

    def find_spec(self, fullname, path, target=None):
        if fullname == PKG or fullname.startswith(PKG + "."):
            return importlib.machinery.PathFinder.find_spec(fullname, path)
        return None


def load_kv_pool():
    """The real kv_pool package (and, through it, its modules)."""
    if not any(isinstance(f, _PoolFiles) for f in sys.meta_path):
        sys.meta_path.insert(0, _PoolFiles())
    for name in [n for n in sys.modules if n == PKG or n.startswith(PKG + ".")]:
        if getattr(sys.modules[name], "__file__", None) is None:
            del sys.modules[name]  # a stand-in imported before the finder was in place
    return importlib.import_module(PKG)


# ---------------------------------------------------------------------------------------------------------------
# libc mmap: VA reservations and fixed mappings, as cuMemAddressReserve / cuMemMap make them

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
PROT_NONE, PROT_RW = 0, 3
MAP_SHARED, MAP_PRIVATE, MAP_FIXED, MAP_ANONYMOUS, MAP_NORESERVE = 0x01, 0x02, 0x10, 0x20, 0x4000
MAP_FAILED = ctypes.c_void_p(-1).value


def _mmap(address, size, prot, flags, fd=-1):
    got = _libc.mmap(address, size, prot, flags, fd, 0)
    if got is None or got == MAP_FAILED:
        raise OSError(ctypes.get_errno(), f"mmap({address}, {size}) failed")
    return int(got)


class FakeCuMemDriver:
    """Stands in for arena.CuMemDriver. An allocation is a memfd (its bytes are real); a VA reservation is a
    PROT_NONE mapping; cuMemMap maps the memfd over it (MAP_FIXED | MAP_SHARED), so two mappings of one allocation
    alias the same bytes, as two imports of one cuMem allocation do. FABRIC handles are tokens of a registry shared by
    every FakeCuMemDriver of the process (another "machine" imports by token); POSIX FDs are real dup'd memfds.

    Fault switches: `refuse_posix_fd` (cuMemCreate refuses FABRIC + POSIX FD together), `wrap` = (base, modulus,
    span): a copy touching base + x for modulus <= x < span touches base + x % modulus instead (a registration that
    wraps), `fail_create` (cuMemCreate runs out of memory), `host_room` (None, or how many more host creates fit
    before cuMemCreate runs out of memory) with `reclaim_frees` (what each `reclaim` call adds to it, in order;
    every call is recorded in `reclaims`, its `by_contiguous` in `reclaim_contiguous`, its `floor` in
    `reclaim_floors`), `node_free_bytes` (None, or each host NUMA node's MemFree: a host create takes its size there,
    a release gives it back, `create_extra` more besides; `node_free` reads it, `min_node_free` the lowest each node
    reached), `host_room_by_numa` (None, or per host NUMA node how many more creates fit there), `contiguous_bytes`
    (None, or each node's free memory in blocks of 2 MiB and more: `node_contiguous`), `compact_result` (`compact`'s
    answer, recorded in `compacts`), `watermarks` (`node_watermarks`). GPUs: device d sits on host
    NUMA node `numa_of[d]` (default d // 2, as on a GB300 node) with PCI bus id 0000:<0x10 + d>:00.0; `current` is
    the device of the calling thread's current context (`use`)."""

    fabric: Dict[bytes, int] = {}

    def __init__(
        self,
        gran: int = 1 << 20,
        refuse_posix_fd: bool = False,
        numa_of: Optional[Dict[int, int]] = None,
    ):
        self.gran = gran
        self.refuse_posix_fd = refuse_posix_fd
        self.numa_of = dict(numa_of or {})
        self.fail_create = False
        self.host_room: Optional[int] = None
        self.reclaim_frees: List[int] = []
        self.reclaims: List[Tuple[int, int]] = []
        self.reclaim_contiguous: List[bool] = []
        self.reclaim_floors: List[Optional[int]] = []
        self.reclaim_prefer: List[bool] = []
        self.reclaim_modes: List[Optional[str]] = []
        self.node_free_bytes: Optional[Dict[int, int]] = None
        self.create_extra = 0
        self.min_node_free: Dict[int, int] = {}
        self.host_room_by_numa: Optional[Dict[int, int]] = None
        self.contiguous_bytes: Optional[Dict[int, int]] = None
        self.compact_result = {"path": "/sys/devices/system/node/node0/compact", "s": 0.0}
        self.compacts: List[int] = []
        self.watermarks: Dict[int, dict] = {}
        self.reclaimable_bytes: Optional[Dict[int, int]] = None
        self.thp_frees: Optional[Dict[int, int]] = None
        self.free_bytes = 0  # mem_info's free device memory
        self.wrap: Optional[Tuple[int, int, int]] = None
        self.calls: List[tuple] = []
        self.handles: Dict[int, dict] = {}
        self.vas: Dict[int, int] = {}
        self.maps: Dict[int, Tuple[int, int]] = {}
        self.access: List[tuple] = []
        self.current: Optional[int] = None
        self.copies = 0
        self._ids = itertools.count(1)
        self._device_buffers: Dict[int, ctypes.Array] = {}

    def use(self, device):
        self.current = int(device)
        self.calls.append(("use", int(device)))

    def current_device(self):
        return self.current

    def host_numa(self, device):
        return int(self.numa_of.get(int(device), int(device) // 2))

    def bus_id(self, device):
        return f"0000:{0x10 + int(device):02x}:00.0"

    def granularity(self, numa, handle_types, device=None):
        self.calls.append(
            ("granularity", numa, handle_types) + (() if device is None else (device,))
        )
        return self.gran

    def create(self, size, numa, handle_types, device=None):
        from tensorrt_llm._torch.pyexecutor.kv_pool.arena import HANDLE_POSIX_FD, ArenaError

        if device is not None:  # GPU memory: the bytes still live in a memfd here
            self.calls.append(("create_device", size, device, handle_types, self.current))
            fd = os.memfd_create("fake-cumem-device")
            os.ftruncate(fd, size)
            return self._handle(
                fd, size, device_memory=device, types=handle_types, device=self.current
            )
        self.calls.append(("create", size, numa, handle_types, self.current))
        if (
            self.fail_create
            or self.host_room == 0
            or (self.host_room_by_numa or {}).get(int(numa)) == 0
        ):
            raise ArenaError("cuMemCreate(HOST_NUMA) failed: CUDA_ERROR_OUT_OF_MEMORY")
        if self.host_room is not None:
            self.host_room -= 1
        if self.host_room_by_numa is not None and int(numa) in self.host_room_by_numa:
            self.host_room_by_numa[int(numa)] -= 1
        if self.refuse_posix_fd and handle_types & HANDLE_POSIX_FD:
            raise ArenaError("cuMemCreate(HOST_NUMA) failed: CUDA_ERROR_NOT_SUPPORTED")
        fd = os.memfd_create("fake-cumem")
        os.ftruncate(fd, size)
        self._take(numa, size + self.create_extra)
        return self._handle(fd, size, numa=numa, types=handle_types, device=self.current)

    def _take(self, numa, nbytes):
        if self.node_free_bytes is not None and numa is not None:
            self.node_free_bytes[int(numa)] = self.node_free_bytes.get(int(numa), 0) - int(nbytes)
            low = self.min_node_free.get(int(numa))
            self.min_node_free[int(numa)] = min(
                self.node_free_bytes[int(numa)], low if low is not None else 1 << 62
            )

    def node_free(self, numa):
        """arena.CuMemDriver.node_free's stand-in: `node_free_bytes` (None when it is not set)."""
        return None if self.node_free_bytes is None else self.node_free_bytes.get(int(numa))

    def node_contiguous(self, numa):
        return None if self.contiguous_bytes is None else self.contiguous_bytes.get(int(numa))

    def compact(self, numa):
        self.calls.append(("compact", int(numa)))
        self.compacts.append(int(numa))
        return dict(self.compact_result)

    def thp_compact(self, numa, nbytes, floor):
        """create's `thp_compact` stand-in: recorded; frees what `thp_frees` says (contiguous bytes gained)."""
        self.calls.append(("thp_compact", int(numa), int(nbytes), floor))
        gain = (self.thp_frees or {}).get(int(numa), 0)
        before = (self.contiguous_bytes or {}).get(int(numa))
        if self.contiguous_bytes is not None and gain:
            self.contiguous_bytes[int(numa)] = (before or 0) + gain
        return {
            "s": 0.0,
            "touched_bytes": int(nbytes),
            "huge_bytes": int(nbytes),
            "floor_stop": False,
            "contiguous_before": before,
            "contiguous_after": (self.contiguous_bytes or {}).get(int(numa)),
            "memfree_before": self.node_free(numa),
            "memfree_after": self.node_free(numa),
        }

    def node_watermarks(self, numa):
        return dict(self.watermarks.get(int(numa), {}))

    def node_reclaimable(self, numa):
        return (self.reclaimable_bytes or {}).get(int(numa))

    def reclaim(self, numa, nbytes, by_contiguous=False, floor=None, prefer=False, mode=None):
        """arena.reclaim_node's stand-in: recorded; frees what `reclaim_frees` says next (host creates)."""
        self.calls.append(("reclaim", int(numa), int(nbytes)))
        self.reclaims.append((int(numa), int(nbytes)))
        self.reclaim_contiguous.append(bool(by_contiguous))
        self.reclaim_floors.append(None if floor is None else int(floor))
        self.reclaim_prefer.append(bool(prefer))
        self.reclaim_modes.append(mode)
        freed = self.reclaim_frees.pop(0) if self.reclaim_frees else 0
        if self.host_room is not None:
            self.host_room += freed
        return {
            "node": int(numa),
            "planned_bytes": int(nbytes),
            "needed_bytes": 0,
            "touched_bytes": 0,
            "s": 0.0,
            "memfree_before": None,
            "memfree_after": None,
            "freed_creates": freed,
        }

    def mem_info(self):
        return self.free_bytes, self.free_bytes * 4

    def _handle(self, fd, size, **info):
        h = next(self._ids)
        self.handles[h] = dict(fd=fd, size=size, **info)
        return h

    def reserve(self, size, align):
        va = _mmap(None, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE)
        self.vas[va] = size
        return va

    def free_va(self, va, size):
        _libc.munmap(va, size)
        del self.vas[va]

    def map(self, va, size, handle):
        if _mmap(va, size, PROT_RW, MAP_SHARED | MAP_FIXED, self.handles[handle]["fd"]) != va:
            raise OSError("fixed mapping moved")
        self.maps[va] = (size, handle)

    def unmap(self, va, size):
        _mmap(va, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE)
        del self.maps[va]

    def release(self, handle):
        info = self.handles.pop(handle)
        os.close(info["fd"])
        if info.get("numa") is not None and "imported" not in info:
            self._take(info["numa"], -(info["size"] + self.create_extra))

    def set_access(self, va, size, devices, host_numa):
        self.access.append((va, size, tuple(devices), host_numa))

    def export(self, handle, kind):
        fd = self.handles[handle]["fd"]
        if kind == "fabric":
            token = os.urandom(16)
            FakeCuMemDriver.fabric[token] = os.dup(fd)
            return token
        return os.dup(fd)

    def import_handle(self, value, kind):
        fd = os.dup(FakeCuMemDriver.fabric[bytes(value)] if kind == "fabric" else int(value))
        self.calls.append(("import", kind))
        return self._handle(fd, os.fstat(fd).st_size, imported=kind)

    def _wrapped(self, address, nbytes):
        if self.wrap is None:
            return [(address, nbytes)]
        base, modulus, span = self.wrap
        out = []
        while nbytes > 0:
            off = address - base
            if not 0 <= off < span:
                return out + [(address, nbytes)]
            step = min(nbytes, modulus - off % modulus, span - off)
            out.append((address if off < modulus else base + off % modulus, step))
            address, nbytes = address + step, nbytes - step
        return out

    def copy_sync(self, dsts, srcs, sizes):
        for dst, src, n in zip(dsts, srcs, sizes):
            self.copies += 1
            data = b"".join(ctypes.string_at(a, k) for a, k in self._wrapped(int(src), int(n)))
            done = 0
            for a, k in self._wrapped(int(dst), int(n)):
                ctypes.memmove(a, data[done : done + k], k)
                done += k

    def device_alloc(self, size):
        buf = (ctypes.c_ubyte * int(size))()
        self._device_buffers[ctypes.addressof(buf)] = buf
        return ctypes.addressof(buf)

    def device_free(self, address):
        del self._device_buffers[int(address)]

    def live(self) -> dict:
        return {
            "handles": len(self.handles),
            "maps": len(self.maps),
            "vas": len(self.vas),
            "device_buffers": len(self._device_buffers),
        }


class FakeTransferEngine:
    """Stands in for mooncake.engine.TransferEngine (the calls MooncakeArena makes)."""

    def __init__(self, port: int = 17777):
        self.port = port
        self.buffers: Dict[int, ctypes.Array] = {}
        self.freed: List[Tuple[int, int]] = []

    def get_rpc_port(self):
        return self.port

    def allocate_managed_buffer(self, length):
        buf = (ctypes.c_ubyte * int(length))()
        self.buffers[ctypes.addressof(buf)] = buf
        return ctypes.addressof(buf)

    def free_managed_buffer(self, address, length):
        self.freed.append((int(address), int(length)))
        self.buffers.pop(int(address))
        return 0


class StreamOrderedCopies:
    """A copy stream as CUDA runs it, for remote.BatchCopier (its `engine` and its `events`). `copy` (l1_peer
    CopyEngine.copy) only queues the copies; they run, in order, when an event recorded after them is waited for
    (`wait`) -- the latest a real stream may be (cudaMemcpyBatchAsync with srcAccessOrderStream reads its source when
    the stream reaches the copy). `host_write` / `host_read` are the CPU touching host bytes: a write into bytes a
    queued copy still has to read or write, or a read of bytes a queued copy still has to write, is recorded in
    `violations` (I3: the staging reuse). Not for timing or operation counts: every call scans every copy
    queued so far (O(copies issued)), so a pass looks as if it grew with the chain; the hot-path budget test
    (test_kv_pool_ctx_hot_path_budget.py) runs the save copier on an O(1) stand-in instead."""

    def __init__(self, fail_on_call: Optional[int] = None):
        self.issued: List[list] = []  # [dst, src, n, ran]
        self.violations: List[tuple] = []
        self.calls = 0
        self.batch_sizes: List[int] = []
        self.pending_at_call: List[int] = []
        self.waits = 0
        self.fail_on_call = fail_on_call

    @property
    def pending(self):
        return [(d, s, n) for d, s, n, ran in self.issued if not ran]

    # CopyEngine
    def copy(self, dsts, srcs, sizes, stream):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            self.issued += [
                [int(d), int(s), int(n), False] for d, s, n in list(zip(dsts, srcs, sizes))[:1]
            ]
            raise RuntimeError("cudaMemcpyAsync failed: injected")
        self.pending_at_call.append(len(self.pending))
        self.batch_sizes.append(len(sizes))
        self.issued += [[int(d), int(s), int(n), False] for d, s, n in zip(dsts, srcs, sizes)]
        return "batched"

    # events
    def record(self, stream):
        return len(self.issued)

    def wait(self, mark):
        self.waits += 1
        for c in self.issued[:mark]:
            if not c[3]:
                ctypes.memmove(c[0], c[1], c[2])
                c[3] = True

    def query(self, mark):
        return all(c[3] for c in self.issued[:mark])

    def release(self, mark):
        pass

    # the CPU
    def host_write(self, address, nbytes):
        for dst, src, n in self.pending:
            for what, start in (("read", src), ("write", dst)):
                if start < address + nbytes and address < start + n:
                    self.violations.append(("cpu write", what, address, nbytes, start, n))

    def host_read(self, address, nbytes):
        for dst, _src, n in self.pending:
            if dst < address + nbytes and address < dst + n:
                self.violations.append(("cpu read", "write", address, nbytes, dst, n))


class FakeCudart:
    """The CUDA runtime calls remote.CudaEvents makes, over a stream stand-in with `record(stream) -> mark`,
    `wait(mark)` and `query(mark)` (StreamOrderedCopies; the hot-path budget's CheapStream): an event is a handle whose
    last record is a mark of that stream. cudaEventSynchronize runs the stream to the mark; cudaEventQuery answers
    NotReady `not_ready` times after each record, then runs the stream to the mark and answers success (the GPU got
    there). `calls` counts every call by name; `created_flags` the flags of every event created; `live` the events
    created and not destroyed. Each thread has a current device, 0 until its cudaSetDevice (as the runtime's);
    `on_device` is the (call, thread name, device) of every event call, `device()` the calling thread's device, and
    `contexts` counts by device every call that makes that GPU's primary context or makes it current: each event call
    (on the thread's device) and each cudaSetDevice (on its device); cudaGetDevice makes none."""

    cudaEventDisableTiming = 0x2
    cudaEventBlockingSync = 0x1

    class cudaError_t:
        cudaSuccess = 0
        cudaErrorNotReady = 600

    def __init__(self, stream=None, not_ready: int = 0):
        self.stream = stream
        self.not_ready = int(not_ready)
        self.calls: Dict[str, int] = {}
        self.created_flags: Dict[int, int] = {}
        self.live: set = set()
        self.on_device: List[Tuple[str, str, int]] = []
        self.contexts: Dict[int, int] = {}
        self._marks: Dict[int, Tuple[Optional[int], int]] = {}
        self._ids = itertools.count(1)
        self._thread = threading.local()

    def device(self) -> int:
        return getattr(self._thread, "device", 0)

    def _call(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        if name not in ("get_device", "set_device"):
            self.on_device.append((name, threading.current_thread().name, self.device()))
            self._context(self.device())

    def _context(self, device: int) -> None:
        self.contexts[device] = self.contexts.get(device, 0) + 1

    def cudaGetDevice(self):
        self._call("get_device")
        return self.cudaError_t.cudaSuccess, self.device()

    def cudaSetDevice(self, device):
        self._call("set_device")
        self._thread.device = int(device)
        self._context(int(device))
        return (self.cudaError_t.cudaSuccess,)

    def cudaEventCreateWithFlags(self, flags):
        self._call("create")
        self.created_flags[int(flags)] = self.created_flags.get(int(flags), 0) + 1
        event = next(self._ids)
        self.live.add(event)
        self._marks[event] = (None, 0)
        return self.cudaError_t.cudaSuccess, event

    def cudaEventRecord(self, event, stream):
        self._call("record")
        self._marks[event] = (
            self.stream.record(stream) if self.stream is not None else None,
            self.not_ready,
        )
        return (self.cudaError_t.cudaSuccess,)

    def _run(self, event) -> None:
        mark, _left = self._marks[event]
        if self.stream is not None and mark is not None:
            self.stream.wait(mark)

    def cudaEventSynchronize(self, event):
        self._call("synchronize")
        self._run(event)
        return (self.cudaError_t.cudaSuccess,)

    def cudaEventQuery(self, event):
        self._call("query")
        mark, left = self._marks[event]
        if left > 0:
            self._marks[event] = (mark, left - 1)
            return (self.cudaError_t.cudaErrorNotReady,)
        self._run(event)
        return (self.cudaError_t.cudaSuccess,)

    def cudaEventDestroy(self, event):
        self._call("destroy")
        self.live.discard(event)
        return (self.cudaError_t.cudaSuccess,)


class FakeClock:
    """time.monotonic / time.sleep for token-bucket tests: sleeping advances the clock."""

    def __init__(self, t: float = 100.0):
        self.t = t
        self.slept: List[float] = []

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.t += seconds
