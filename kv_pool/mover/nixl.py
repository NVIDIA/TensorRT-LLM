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
"""The mover between ranks: block bytes over the engine's transfer agent (NIXL), one-sided.

A rank owns up to two stores of blocks: the KV memory of its GPU, and a piece of host memory. Both have the same
shape (`Layout`): a few regions, and slot `s` of region `r` is at `base_r + stride_r * s`. A block is one slot index,
so one address range per region.

The rank that starts a transfer names its own slots and the other rank's slots. The other rank does nothing: its
memory was registered when it attached, and its description travelled through the master. So a read from a GPU that
is decoding costs that GPU's process no call and no thread.

Nothing here runs on the executor thread. Calls release the interpreter lock while bytes move.
"""

import os
import random
import threading
import time
from dataclasses import dataclass, field

import numpy as np

VRAM, DRAM = "VRAM", "DRAM"
READ, WRITE = "read", "write"


@dataclass
class Layout:
    """Where the blocks of one store are. Plain data: it is sent to the master and to other ranks."""

    kind: str  # VRAM or DRAM
    device: int  # CUDA device of a VRAM store, 0 for DRAM
    regions: list  # (base, stride, size) per region, in region order
    nslots: int
    owner: str = ""  # agent name of the rank that owns the memory
    node: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def block_bytes(self):
        return sum(int(r[2]) for r in self.regions)

    def spans(self):
        """Address ranges that cover every slot, merged: what has to be registered."""
        raw = sorted(
            (int(b), int(b) + int(st) * (self.nslots - 1) + int(sz)) for b, st, sz in self.regions
        )
        out = []
        for a, e in raw:
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], e))
            else:
                out.append((a, e))
        return out

    def fingerprint(self):
        """Two stores can exchange whole blocks only if this is equal."""
        return tuple(int(r[2]) for r in self.regions)


def host_layout(base, nslots, like, owner="", node=""):
    """A host store with the regions of `like`, laid out one region after the other from `base`."""
    regions, off = [], 0
    for _, _, size in like.regions:
        regions.append((int(base) + off, int(size), int(size)))
        off += int(size) * int(nslots)
    return Layout(DRAM, 0, regions, int(nslots), owner, node)


def host_bytes(nslots, like):
    return int(nslots) * like.block_bytes


def gpu_numa_node(device):
    """NUMA node of a CUDA device, or None if the system does not say."""
    try:
        import torch

        pr = torch.cuda.get_device_properties(device)
        path = f"/sys/bus/pci/devices/{pr.pci_domain_id:04x}:{pr.pci_bus_id:02x}:{pr.pci_device_id:02x}.0/numa_node"
        with open(path) as fh:
            node = int(fh.read().strip())
        return node if node >= 0 else None
    except Exception:  # noqa: BLE001 - no topology information: the memory goes where the system puts it
        return None


class HostMemory:
    """Plain anonymous host memory for a host store.

    Its pages become real, and locked, when the mover registers it, inside a call that does not hold the interpreter
    lock.

    `numa_node` puts the pages on that NUMA node. Copies between a GPU and host memory, local or over the network
    cards, are several times faster when the host memory is on the node the GPU and its network cards hang on.
    """

    def __init__(self, nbytes, numa_node=None):
        import ctypes
        import mmap

        self.nbytes = int(nbytes)
        self._map = mmap.mmap(-1, self.nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self.address = ctypes.addressof(ctypes.c_char.from_buffer(self._map))
        self.numa_node = None
        if numa_node is not None:
            self.numa_node = int(numa_node) if self._bind(int(numa_node)) else None

    def _bind(self, node):
        """mbind(MPOL_BIND) on the whole range, before any page exists."""
        import ctypes
        import platform

        nr = {"aarch64": 235, "x86_64": 237}.get(platform.machine())
        if nr is None:
            return False
        libc = ctypes.CDLL(None, use_errno=True)
        mask = (ctypes.c_ulong * 16)()
        mask[node // 64] = 1 << (node % 64)
        rc = libc.syscall(
            ctypes.c_long(nr),
            ctypes.c_void_p(self.address),
            ctypes.c_ulong(self.nbytes),
            ctypes.c_int(2),
            mask,
            ctypes.c_ulong(16 * 64 + 1),
            ctypes.c_uint(0),
        )
        return rc == 0

    def view(self):
        return np.frombuffer(self._map, dtype=np.uint8)


def pieces(local, lslots, remote, rslots):
    """Address ranges for moving blocks between two stores: arrays (local address, remote address, bytes).

    A run of slots that are next to each other on both sides, going up or going down on both, becomes one range
    when the slots are packed (stride equals size). The page manager hands out slots going down.
    """
    ls = np.asarray(lslots, np.int64)
    rs = np.asarray(rslots, np.int64)
    if ls.size != rs.size:
        raise ValueError("slot lists differ in length")
    if local.fingerprint() != remote.fingerprint():
        raise ValueError(f"layouts differ: {local.fingerprint()} and {remote.fingerprint()}")
    if not ls.size:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int64)
    dl, dr = np.diff(ls), np.diff(rs)
    joined = (dl == dr) & (np.abs(dl) == 1)  # block j+1 continues the range of block j
    if joined.size > 1:
        joined[1:] &= ~(
            joined[:-1] & (dl[1:] != dl[:-1])
        )  # a change of direction starts a new range
    starts = np.concatenate(([0], np.flatnonzero(~joined) + 1))
    ends = np.concatenate((starts[1:], [ls.size])) - 1
    lens = ends - starts + 1
    lo_l, lo_r = np.minimum(ls[starts], ls[ends]), np.minimum(rs[starts], rs[ends])
    la, ra, nb = [], [], []
    for (lb, lst, lsz), (rb, rst, rsz) in zip(local.regions, remote.regions):
        if lst == lsz and rst == rsz:
            la.append(lb + lst * lo_l)
            ra.append(rb + rst * lo_r)
            nb.append(lsz * lens)
        else:
            la.append(lb + lst * ls)
            ra.append(rb + rst * rs)
            nb.append(np.full(ls.size, lsz, np.int64))
    return np.concatenate(la), np.concatenate(ra), np.concatenate(nb)


def cut(la, ra, nb, limit):
    """The same ranges with none longer than `limit` bytes (0: no limit)."""
    if not limit or not la.size or int(nb.max()) <= limit:
        return la, ra, nb
    parts = -(-nb // limit)  # how many ranges each one becomes
    idx = np.repeat(np.arange(nb.size), parts)
    off = (np.arange(idx.size) - (np.cumsum(parts) - parts)[idx]) * limit
    return la[idx] + off, ra[idx] + off, np.minimum(limit, nb[idx] - off)


class TransferFailed(RuntimeError):
    pass


# The unit in which a GPU store's memory is mapped, when its owner did not say (the KV page manager's unit for a
# tier above 16 GiB before the larger units: 2 MiB << 4).
DEFAULT_UNIT = 32 << 20
# Test hook, off by default: "lo,hi" or "lo,hi,share" in milliseconds. Each first read of a unit of another rank's
# GPU memory (the read the transport has to import and map that unit for) waits a time drawn uniformly from
# [lo, hi] ms; with `share`, only that share of them does. It emulates a cluster whose fabric imports are slow on a
# cluster whose imports are fast. Never set it in a benchmark run.
IMPORT_DELAY_ENV = "TRTLLM_KV_POOL_TEST_IMPORT_DELAY_MS"


def vmm_unit(address):
    """Size of the mapped allocation that holds `address` (the unit the transport imports), or None."""
    try:
        try:
            from cuda.bindings import driver as cu
        except ImportError:
            from cuda import cuda as cu
        err, _, size = cu.cuMemGetAddressRange(int(address))
        return int(size) if err == cu.CUresult.CUDA_SUCCESS and int(size) > 0 else None
    except Exception:  # noqa: BLE001 - no driver binding: the default unit is used
        return None


def device_list(text):
    """The transport's form of a network device list: names joined by ", ", without ports (NIXL adds ':1')."""
    names = [d.strip().split(":")[0] for d in str(text).replace(";", ",").split(",")]
    return ", ".join(d for d in names if d)


def parse_import_delay(text):
    """(lo_s, hi_s, share) from IMPORT_DELAY_ENV, or None when the hook is off."""
    if not text or str(text).strip() in ("", "0"):
        return None
    v = [float(x) for x in str(text).split(",")]
    lo, hi = (v[0], v[1]) if len(v) > 1 else (v[0], v[0])
    share = v[2] if len(v) > 2 else 1.0
    if lo < 0 or hi < lo or not 0.0 < share <= 1.0:
        raise ValueError(
            f"{IMPORT_DELAY_ENV}={text!r}: want lo,hi[,share] with 0 <= lo <= hi and 0 < share <= 1"
        )
    return lo / 1000.0, hi / 1000.0, share


class NixlMover:
    """One per rank. Registers the rank's stores, knows the other ranks, and moves blocks."""

    def __init__(
        self,
        name,
        rank=0,
        world=1,
        threads=8,
        max_ranges=4096,
        poll_s=0.0002,
        params=None,
        max_range=0,
    ):
        """`params`: parameters of the transport backend for this agent, by name; they replace the defaults below.

        `max_range`: no range handed to the agent is longer than this many bytes (0: no limit).

        The agent runs without the transport's peer-failure handling (`ucx_error_handling_mode` is "none"). The
        pool has no recovery from a lost rank, so that handling buys nothing here, and with it (UCX 1.22) a
        transfer of more than 32 MiB between GPU memory and another node's host memory fails now and then with a
        remote access error, which closes the connection to that rank for good.

        `device_list` in `params` gives this agent its own network devices (the transport's NET_DEVICES for this
        agent only, whatever UCX_NET_DEVICES says): the pool can move host blocks over RDMA cards while the engine's
        own transfer agent keeps the devices of the environment. Names may be separated by ',' or ';'.
        """
        from tensorrt_llm import tensorrt_llm_transfer_agent_binding as b

        self._b = b
        self.name = name
        self.max_ranges = int(max_ranges)
        self.max_range = int(max_range)
        self.poll_s = float(poll_s)
        backend = {"num_threads": str(int(threads)), "ucx_error_handling_mode": "none"}
        backend.update({str(k): str(v) for k, v in (params or {}).items()})
        if "device_list" in backend:
            backend["device_list"] = device_list(backend["device_list"])
        self.backend = backend
        self.agent = b.NixlTransferAgent(
            b.BaseAgentConfig(
                name,
                True,
                multi_thread=False,
                use_listen_thread=False,
                enable_telemetry=False,
                backend_params=backend,
                rank=int(rank),
                world_size=int(world),
            )
        )
        self._registered = []
        self.peers = set()
        self.stats = dict(
            reads=0,
            writes=0,
            bytes_read=0,
            bytes_written=0,
            read_s=0.0,
            write_s=0.0,
            ranges=0,
            requests=0,
            first_touch=0,
            import_wait_s=0.0,
        )
        # Units of other ranks' GPU memory this rank has read: the transport imports a unit at its first read and
        # keeps the mapping, so a read of a unit not in here is an import.
        self._touched = set()
        self._spans = {}
        self._touch_lock = threading.Lock()
        self._import_delay = parse_import_delay(os.environ.get(IMPORT_DELAY_ENV))
        self._rng = random.Random(int(rank) * 7919 + 17)

    def _type(self, kind):
        return self._b.MemoryType.VRAM if kind == VRAM else self._b.MemoryType.DRAM

    # ----------------------------------------------------------- registration
    def register(self, layout):
        """Register a store of this rank. All registrations come before `desc()`."""
        descs = self._b.MemoryDescs(
            self._type(layout.kind), [(a, e - a, int(layout.device)) for a, e in layout.spans()]
        )
        self.agent.register_memory(descs)
        self._registered.append(descs)

    def desc(self):
        """What another rank needs to reach this rank's stores. Take it after every `register`."""
        return bytes(self.agent.get_local_agent_desc().serialize())

    def add_peer(self, name, desc):
        if name == self.name or name in self.peers:
            return
        self.agent.load_remote_agent(name, self._b.AgentDesc.deserialize(bytes(desc)))
        self.peers.add(name)

    # ---------------------------------------------------------------- moving
    def _first_touch(self, remote, ra, nb):
        """How many units of `remote`'s GPU memory the ranges (ra, nb) reach for the first time from this rank."""
        unit = int(remote.extra.get("unit") or DEFAULT_UNIT)
        spans = self._spans.get(remote.owner)
        if spans is None:
            spans = self._spans[remote.owner] = np.asarray(remote.spans(), np.int64).reshape(-1, 2)
        k = np.clip(np.searchsorted(spans[:, 0], ra, side="right") - 1, 0, len(spans) - 1)
        base = spans[k, 0]
        lo = (ra - base) // unit
        counts = (ra + nb - 1 - base) // unit - lo + 1
        # every unit index each range reaches, tagged with its span
        first = np.repeat(lo + (k.astype(np.int64) << 40), counts)
        step = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(
            np.cumsum(counts) - counts, counts
        )
        ids = np.unique(first + step).tolist()
        owner = remote.owner
        with self._touch_lock:
            new = [i for i in ids if (owner, i) not in self._touched]
            self._touched.update((owner, i) for i in new)
        return len(new)

    def move(self, op, local, lslots, remote, rslots, info=None):
        """Read blocks from `remote` into `local`, or write them from `local` to `remote`. Blocks until done.

        Raises TransferFailed. A transfer that was started is always waited for: a one-sided transfer cannot be
        taken back, and the caller must not reuse the slots before it has ended.

        `info`, a dict, receives `first_touch` (units of another rank's GPU memory this read reached first: the
        transport's imports) and `import_wait_s` (the test hook's waits).
        """
        la, ra, nb = cut(*pieces(local, lslots, remote, rslots), self.max_range)
        if not la.size:
            return 0
        if remote.owner not in self.peers:
            raise TransferFailed(f"{self.name}: rank {remote.owner} is not known here")
        b = self._b
        nixl_op = b.TransferOp.READ if op == READ else b.TransferOp.WRITE
        lt, rt = self._type(local.kind), self._type(remote.kind)
        ld, rd = int(local.device), int(remote.device)
        new, waited = 0, 0.0
        if op == READ and remote.kind == VRAM:
            new = self._first_touch(remote, ra, nb)
            if new and self._import_delay is not None:
                lo, hi, share = self._import_delay
                waited = sum(
                    self._rng.uniform(lo, hi) for _ in range(new) if self._rng.random() < share
                )
                time.sleep(waited)
        if info is not None:
            info["first_touch"] = info.get("first_touch", 0) + new
            info["import_wait_s"] = info.get("import_wait_s", 0.0) + waited
        t0 = time.perf_counter()
        pending = []
        failed = None
        for i in range(0, la.size, self.max_ranges):
            j = min(i + self.max_ranges, la.size)
            n = nb[i:j].tolist()
            # fresh descriptor lists for every request
            ldesc = b.MemoryDescs(lt, list(zip(la[i:j].tolist(), n, [ld] * (j - i))))
            rdesc = b.MemoryDescs(rt, list(zip(ra[i:j].tolist(), n, [rd] * (j - i))))
            try:
                pending.append(
                    self.agent.submit_transfer_requests(
                        b.TransferRequest(nixl_op, ldesc, rdesc, remote.owner, None)
                    )
                )
            except Exception as e:  # noqa: BLE001 - what was submitted before still has to be waited for
                failed = repr(e)
                break
        ok, in_progress = b.TransferState.SUCCESS, b.TransferState.IN_PROGRESS
        for st in pending:
            while True:
                state = st.wait(0)
                if state == ok:
                    break
                if state != in_progress:
                    failed = failed or f"transfer state {state}"
                    break
                time.sleep(self.poll_s)
        dt = time.perf_counter() - t0
        total = int(nb.sum())
        s = self.stats
        s["requests"] += len(pending)
        s["ranges"] += int(la.size)
        s["first_touch"] += new
        s["import_wait_s"] += waited
        if op == READ:
            s["reads"] += 1
            s["bytes_read"] += total
            s["read_s"] += dt
        else:
            s["writes"] += 1
            s["bytes_written"] += total
            s["write_s"] += dt
        if failed:
            raise TransferFailed(
                f"{self.name}: {op} of {la.size} ranges with {remote.owner} failed: {failed}"
            )
        return total

    def close(self):
        for d in self._registered:
            try:
                self.agent.deregister_memory(d)
            except Exception:  # noqa: BLE001, S110 - shutting down
                pass
        self._registered = []


class LocalCopier:
    """Copies between the GPU store and the host store of the same rank.

    Or inside the GPU store, on a stream of its own.
    """

    def __init__(self):
        import torch

        try:
            from cuda.bindings import runtime as cudart
        except ImportError:
            from cuda import cudart
        self._rt = cudart
        self._stream = torch.cuda.Stream()
        self._handle = int(self._stream.cuda_stream)

    def copy(self, dst, dslots, src, sslots):
        """Copy blocks from `src` to `dst` on the same rank; blocks until done.

        One of them is VRAM and the other DRAM, or both are VRAM, which is a copy between slots of the same GPU (the
        slots must differ).
        """
        da, sa, nb = pieces(dst, dslots, src, sslots)
        rt = self._rt
        if src.kind == VRAM and dst.kind == VRAM:
            kind = rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
        elif src.kind == VRAM:
            kind = rt.cudaMemcpyKind.cudaMemcpyDeviceToHost
        else:
            kind = rt.cudaMemcpyKind.cudaMemcpyHostToDevice
        ok = rt.cudaError_t.cudaSuccess
        for d, s, n in zip(da.tolist(), sa.tolist(), nb.tolist()):
            status = rt.cudaMemcpyAsync(d, s, n, kind, self._handle)[0]
            if status != ok:
                raise TransferFailed(
                    f"cudaMemcpyAsync failed with {status}: dst={d:#x} src={s:#x} bytes={n}"
                )
        status = rt.cudaStreamSynchronize(self._handle)[0]
        if status != ok:
            raise TransferFailed(f"cudaStreamSynchronize failed with {status}")
        return int(nb.sum())
