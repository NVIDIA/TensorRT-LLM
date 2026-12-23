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
"""Opt-in host-memory preparation around the KV cache manager v2 host tier.

The host tier is anonymous memory advised for transparent huge pages. Where the
huge-page faults fall back to base pages when the tier is allocated, the kernel
later collapses those ranges (khugepaged) and migrates their pages (compaction)
while the server runs, and whatever touches a range or page in transit waits.
These helpers move that work to startup. Each is a no-op unless its
environment variable is set to ``1``:

* ``TRTLLM_KV_HOST_TIER_DROP_PAGE_CACHE``: before the KV cache managers are
  built, drop this node's page cache of the checkpoint files with
  ``posix_fadvise(POSIX_FADV_DONTNEED)``. The host tier is then allocated from
  memory the cache no longer holds, and the cache is not released later, while
  serving.
* ``TRTLLM_KV_HOST_TIER_COLLAPSE``: after the KV cache manager v2 has created
  its host tier, collapse the new host-tier mappings into huge pages with
  ``madvise(MADV_COLLAPSE)``.
* ``TRTLLM_KV_HOST_TIER_ESTIMATION_FINAL_SIZE``: the KV cache estimation pass
  keeps the configured ``host_cache_size`` instead of falling back to the
  automatic host tier, which is sized like the estimation's device quota and is
  prefaulted and page-locked for the whole estimation. With an explicit,
  smaller final host tier this removes a transient host-memory peak at startup;
  the device estimate does not depend on the host tier.

One more knob addresses NUMA placement. The host tier is prefaulted by the rank's
threads, so its pages fill the rank's own NUMA node first. When the tiers of
the ranks on one socket, their processes and other node memory exceed that
node, the launch policy (``numactl -m 0,1`` or the default policy) puts the
overflow on the other node without notice. The overflow is then whatever is
allocated after the tier: KV cache manager structures and the heap that grows
while serving, which the CPU walks on every scheduling step. Remote access to
them is slower than local access.

* ``TRTLLM_KV_HOST_TIER_NUMA_RESERVE_GIB``: a positive number of GiB. While the
  KV cache manager v2 builds its host tier, hold that many bytes resident on the
  NUMA node of this rank's CPU affinity (``mbind(MPOL_BIND)``, then populated),
  and release them after every rank has built its tier. Overflow then goes to
  the tail of the host tier, which only the GPU reads, and the released bytes
  stay free on the local node for the later allocations. A bare number applies
  to the ranks of every NUMA node; ``<node>:<GiB>`` pairs separated by commas
  (for example ``1:16``) apply only to the ranks whose CPU affinity is on a
  listed node, so the reserve is held only where the node is expected to fill.
  Every rank holding the reserve adds it to the job's memory peak while the
  tiers are built. Unset, empty, ``0`` or invalid: off. With the reserve set,
  every rank also logs, after the host tier is built, how many of its bytes sit
  on each NUMA node (``move_pages`` on sampled pages) and the free memory of
  every node; that census only reads.

* ``TRTLLM_KV_HOST_TIER_NUMA_BIND``: ``1`` binds the host tier to the NUMA node of this
  rank's GPU. The tier is prefaulted by threads that inherit the building thread's memory
  policy. Under the default policy two kernel fallbacks put tier pages on the other node
  while the GPU's node still holds reclaimable page cache: a huge-page fault of a
  ``MADV_HUGEPAGE`` range that cannot be served locally without reclaim retries on any
  node, and a base-page fault takes another node's free pages before reclaiming the local
  page cache (``zone_reclaim_mode`` 0). GPU copies to and from those pages cross the
  socket link. With the knob set, the building thread runs under ``MPOL_BIND`` to the
  GPU's node (``set_mempolicy``) while the KV cache manager v2 builds its host tier, so the
  prefault reclaims local page cache instead of spilling, and the previous policy is
  restored once every rank has built its tier. The bind is skipped (and logged) when the
  node's free plus reclaimable file memory does not cover the tiers that land on it: this
  rank's host quota, plus, for every other GPU attached to the node, the largest host tier
  of another rank of this host (from the ``TRTLLM_PP_STAGE_HOST_BALANCE`` plan when it ran,
  else this rank's quota), plus a 16 GiB floor, so the bind never runs the node out of
  memory. Unset, empty or ``0``: off. Placement only; the tier's contents and size do not
  change. With the knob set the census above is logged too.

None needs privileges. Failures are logged and otherwise ignored.
"""

import ctypes
import os
import platform
import sys
import time
from typing import Dict, Iterable, List, Optional, Tuple

from tensorrt_llm.logger import logger

DROP_PAGE_CACHE_ENV = "TRTLLM_KV_HOST_TIER_DROP_PAGE_CACHE"
COLLAPSE_ENV = "TRTLLM_KV_HOST_TIER_COLLAPSE"
ESTIMATION_FINAL_SIZE_ENV = "TRTLLM_KV_HOST_TIER_ESTIMATION_FINAL_SIZE"
NUMA_RESERVE_ENV = "TRTLLM_KV_HOST_TIER_NUMA_RESERVE_GIB"
NUMA_BIND_ENV = "TRTLLM_KV_HOST_TIER_NUMA_BIND"

# From <linux/mman.h>; Python's mmap module does not export it.
_MADV_COLLAPSE = 25
_MIN_MAPPING_BYTES = 64 << 20

# From <linux/mman.h>, <sys/mman.h> and <linux/mempolicy.h>.
_PROT_READ_WRITE = 0x1 | 0x2
_MAP_PRIVATE_ANONYMOUS_NORESERVE = 0x02 | 0x20 | 0x4000
_MAP_FAILED = ctypes.c_void_p(-1).value
_MADV_POPULATE_WRITE = 23
_MPOL_BIND = 2
_MPOL_MF_STRICT = 1
# mbind, move_pages, get_mempolicy and set_mempolicy system call numbers per architecture
# (asm-generic for aarch64).
_SYSCALLS = {"aarch64": (235, 239, 236, 237), "x86_64": (237, 279, 239, 238)}
_MPOL_DEFAULT = 0
# The bind leaves at least this much of the node free beyond the host tiers it places there.
_BIND_FLOOR_BYTES = 16 << 30
# The reserve never takes the last GiB of its node.
_RESERVE_FLOOR_BYTES = 4 << 30
# One census sample per this many bytes of host-tier mapping.
_CENSUS_STEP_BYTES = 2 << 20
_GIB = float(1 << 30)

AddressRange = Tuple[int, int]


def drop_page_cache_enabled() -> bool:
    return os.environ.get(DROP_PAGE_CACHE_ENV) == "1"


def collapse_enabled() -> bool:
    return os.environ.get(COLLAPSE_ENV) == "1"


def estimation_final_size_enabled() -> bool:
    return os.environ.get(ESTIMATION_FINAL_SIZE_ENV) == "1"


def _iter_files(roots: Iterable[Optional[str]]) -> Iterable[str]:
    seen = set()
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for name in filenames:
                path = os.path.realpath(os.path.join(dirpath, name))
                if path not in seen and os.path.isfile(path):
                    seen.add(path)
                    yield path


def drop_page_cache(roots: Iterable[Optional[str]]) -> None:
    """Drop this node's page cache of every regular file under ``roots``."""
    start = time.monotonic()
    num_files = 0
    num_bytes = 0
    for path in _iter_files(roots):
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            num_bytes += os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            num_files += 1
        except OSError as error:
            logger.warning(f"{DROP_PAGE_CACHE_ENV}: posix_fadvise({path}) failed: {error}")
        finally:
            os.close(fd)
    logger.info(
        f"{DROP_PAGE_CACHE_ENV}: dropped the page cache of {num_files} files "
        f"({num_bytes / (1 << 30):.1f} GiB) in {time.monotonic() - start:.1f} s"
    )


def anonymous_mappings() -> List[AddressRange]:
    """Return the private anonymous read-write mappings of at least 64 MiB."""
    ranges = []
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                fields = line.split()
                # An anonymous mapping has no pathname field.
                if len(fields) != 5 or fields[1] != "rw-p":
                    continue
                begin, end = (int(x, 16) for x in fields[0].split("-"))
                if end - begin >= _MIN_MAPPING_BYTES:
                    ranges.append((begin, end))
    except OSError as error:
        logger.warning(f"{COLLAPSE_ENV}: cannot read /proc/self/maps: {error}")
    return ranges


def _anon_huge_bytes() -> int:
    try:
        with open("/proc/self/smaps_rollup") as rollup:
            for line in rollup:
                if line.startswith("AnonHugePages:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return -1


def _huge_page_bytes() -> int:
    try:
        with open("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size") as f:
            return int(f.read())
    except (OSError, ValueError):
        return 0


def collapse_new_mappings(
    before: List[AddressRange], exclude: Iterable[Tuple[int, int]] = ()
) -> None:
    """``MADV_COLLAPSE`` the anonymous mappings that are not in ``before``.

    ``exclude`` lists (base, bytes) ranges never to touch, such as GPU-only mappings of remote memory.
    """
    huge = _huge_page_bytes()
    known = set(before)
    excluded = [(base, base + size) for base, size in exclude]
    targets = [
        r
        for r in anonymous_mappings()
        if r not in known and not any(r[0] < end and begin < r[1] for begin, end in excluded)
    ]
    if huge <= 0 or not targets:
        logger.info(
            f"{COLLAPSE_ENV}: nothing to collapse (huge page {huge} B, {len(targets)} new mappings)"
        )
        return
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.madvise.restype = ctypes.c_int
    start = time.monotonic()
    huge_before = _anon_huge_bytes()
    collapsed = 0
    errors = {}
    for begin, end in targets:
        first = (begin + huge - 1) // huge * huge
        for addr in range(first, end - huge + 1, huge):
            if libc.madvise(ctypes.c_void_p(addr), huge, _MADV_COLLAPSE) == 0:
                collapsed += 1
            else:
                err = ctypes.get_errno()
                errors[err] = errors.get(err, 0) + 1
    total = sum(end - begin for begin, end in targets)
    logger.info(
        f"{COLLAPSE_ENV}: {len(targets)} new mappings ({total / (1 << 30):.1f} GiB): "
        f"{collapsed} huge pages collapsed or already huge, failures by errno {errors}; "
        f"AnonHugePages {huge_before / (1 << 30):.1f} -> {_anon_huge_bytes() / (1 << 30):.1f} GiB "
        f"in {time.monotonic() - start:.1f} s"
    )


def _gib_to_bytes(text: str) -> int:
    """Return a positive finite GiB count in bytes, else 0."""
    gib = float(text)
    if not gib > 0 or gib == float("inf"):
        return 0
    return int(gib * (1 << 30))


def _numa_reserve_spec() -> Dict[Optional[int], int]:
    """Parse ``TRTLLM_KV_HOST_TIER_NUMA_RESERVE_GIB`` into bytes per NUMA node.

    The key None stands for every node (a bare number). An empty result means off.
    """
    text = os.environ.get(NUMA_RESERVE_ENV, "").strip()
    if not text:
        return {}
    try:
        if ":" not in text:
            size = _gib_to_bytes(text)
            return {None: size} if size > 0 else {}
        spec: Dict[Optional[int], int] = {}
        for item in text.split(","):
            node, _, gib = item.strip().partition(":")
            size = _gib_to_bytes(gib)
            if int(node) < 0:
                raise ValueError(f"negative node {node}")
            if size > 0:
                spec[int(node)] = size
        return spec
    except ValueError:
        logger.warning(
            f"{NUMA_RESERVE_ENV}={text!r} is neither a number nor <node>:<GiB> pairs; the "
            "reserve is off"
        )
        return {}


def numa_bind_enabled() -> bool:
    return os.environ.get(NUMA_BIND_ENV, "").strip() not in ("", "0")


# (hostname per rank, balanced host tier bytes per rank) of the last stage-host-balance plan.
_STAGE_PLAN: Optional[Tuple[List[Optional[str]], Tuple[int, ...]]] = None


def _record_stage_plans() -> None:
    """Keep the stage-host-balance plan the bind guard sizes the node's tiers from."""
    try:
        from . import pp_stage_host_balance as balance
    except ImportError:
        return
    original = balance.plan_stage_host_tiers
    if getattr(original, "_numa_bind_recorder", False):
        return

    def recorder(shapes, *args, **kwargs):
        global _STAGE_PLAN
        plan, reason = original(shapes, *args, **kwargs)
        if plan is not None:
            _STAGE_PLAN = (
                [None if shape is None else shape.hostname for shape in shapes],
                tuple(plan.host_bytes),
            )
        return plan, reason

    recorder._numa_bind_recorder = True
    balance.plan_stage_host_tiers = recorder


def _peer_host_tier_bytes(rank: int, own: int) -> Tuple[int, str]:
    """Largest host tier of another rank of this host, from the balance plan, else ``own``."""
    if _STAGE_PLAN is not None and 0 <= rank < len(_STAGE_PLAN[1]):
        hosts, sizes = _STAGE_PLAN
        peers = [size for i, size in enumerate(sizes) if i != rank and hosts[i] == hosts[rank]]
        if peers:
            return max(peers), "balance plan"
    return own, "own quota"


def numa_reserve_enabled() -> bool:
    """True when the reserve or the bind is set: the caller then brackets the host-tier build."""
    return bool(_numa_reserve_spec()) or numa_bind_enabled()


def numa_reserve_bytes(node: Optional[int] = None) -> int:
    """Return the reserve in bytes for the ranks of NUMA node ``node``; 0 means none.

    A bare number applies to every node, including an unknown one (``None``).
    """
    spec = _numa_reserve_spec()
    if None in spec:
        return spec[None]
    return spec.get(node, 0) if node is not None else 0


def _cgroup_memory_text() -> str:
    """Return ``memory.current`` / ``memory.max`` in GiB of the nearest limited cgroup in view.

    Inside a container's cgroup namespace this is the cgroup the container sees, which may
    exclude memory charged above it (for example a container root file system on tmpfs).
    """
    base = "/sys/fs/cgroup"
    try:
        with open("/proc/self/cgroup") as f:
            path = next((line.strip()[3:] for line in f if line.startswith("0::")), "")
    except OSError:
        return "cgroup -"
    parts = [part for part in path.split("/") if part]
    directories = [
        base + "".join(f"/{part}" for part in parts[:n]) for n in range(len(parts), 0, -1)
    ]
    text = "cgroup -"
    for directory in directories + [base]:
        try:
            with open(f"{directory}/memory.max") as f:
                limit = f.read().strip()
            with open(f"{directory}/memory.current") as f:
                current = int(f.read())
            limit_text = "unlimited" if limit == "max" else f"{int(limit) / _GIB:.1f}"
        except (OSError, ValueError):
            continue
        text = f"cgroup current {current / _GIB:.1f} max {limit_text} GiB"
        if limit != "max":
            break
    return text


def _parse_cpulist(text: str) -> List[int]:
    cpus = []
    for token in text.strip().split(","):
        if not token:
            continue
        first, _, last = token.partition("-")
        cpus.extend(range(int(first), int(last or first) + 1))
    return cpus


def _numa_nodes() -> List[int]:
    """Return the NUMA nodes that have CPUs, from sysfs."""
    nodes = []
    base = "/sys/devices/system/node"
    try:
        names = os.listdir(base)
    except OSError:
        return nodes
    for name in names:
        if name.startswith("node") and name[4:].isdigit():
            try:
                with open(f"{base}/{name}/cpulist") as f:
                    if _parse_cpulist(f.read()):
                        nodes.append(int(name[4:]))
            except (OSError, ValueError):
                continue
    return sorted(nodes)


def cpu_numa_node() -> Optional[int]:
    """Return the NUMA node that holds every CPU of this process's affinity, else None."""
    try:
        affinity = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return None
    for node in _numa_nodes():
        try:
            with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
                cpus = set(_parse_cpulist(f.read()))
        except (OSError, ValueError):
            continue
        if affinity and affinity <= cpus:
            return node
    return None


def node_free_bytes(node: int) -> int:
    """Return ``MemFree`` of one NUMA node in bytes, or -1 when unknown."""
    try:
        with open(f"/sys/devices/system/node/node{node}/meminfo") as f:
            for line in f:
                fields = line.split()
                # "Node <n> MemFree: <kB> kB"
                if len(fields) >= 4 and fields[2] == "MemFree:":
                    return int(fields[3]) * 1024
    except (OSError, ValueError):
        pass
    return -1


def node_meminfo_bytes(node: int) -> Dict[str, int]:
    """Return the fields of one NUMA node's meminfo in bytes (empty when unreadable)."""
    out: Dict[str, int] = {}
    try:
        with open(f"/sys/devices/system/node/node{node}/meminfo") as f:
            for line in f:
                fields = line.split()
                # "Node <n> <Field>: <kB> kB"
                if len(fields) >= 4 and fields[2].endswith(":"):
                    out[fields[2][:-1]] = int(fields[3]) * 1024
    except (OSError, ValueError):
        pass
    return out


def gpu_numa_node() -> Optional[int]:
    """Return the NUMA node of the current CUDA device's PCI function, else None."""
    try:
        import torch

        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        with open(f"/sys/bus/pci/devices/{bdf}/numa_node") as f:
            node = int(f.read())
        return node if node >= 0 else None
    except Exception:  # noqa: BLE001 - any failure means "unknown"; the caller falls back.
        return None


def _gpus_on_node(node: int) -> int:
    """Return how many NVIDIA PCI functions sit on ``node`` (0 when unknown)."""
    base = "/sys/bus/pci/drivers/nvidia"
    count = 0
    try:
        names = os.listdir(base)
    except OSError:
        return 0
    for name in names:
        try:
            with open(f"{base}/{name}/numa_node") as f:
                count += int(f.read()) == node
        except (OSError, ValueError):
            continue
    return count


def _free_text() -> str:
    return " ".join(f"n{n}={node_free_bytes(n) / _GIB:.1f}" for n in _numa_nodes())


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    libc.mmap.restype = ctypes.c_void_p
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.munmap.restype = ctypes.c_int
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.madvise.restype = ctypes.c_int
    libc.syscall.restype = ctypes.c_long
    return libc


def _syscall_numbers() -> Optional[Tuple[int, int]]:
    return _SYSCALLS.get(platform.machine())


class LocalNumaReserve:
    """Bytes held resident on this rank's NUMA node while the host tier is built.

    ``acquire`` maps anonymous memory, binds it to the node of the process's CPU affinity with
    ``mbind(MPOL_BIND)`` and populates it; ``release`` unmaps it. Every failure leaves nothing
    held and is logged.
    """

    def __init__(self, rank: int, node: int, addr: int, size: int, requested: int):
        self.rank = rank
        self.node = node
        self._addr = addr
        self.size = size
        self.requested = requested
        self._start = time.monotonic()
        self._libc = _libc()

    @classmethod
    def acquire(cls, rank: int, requested: int) -> Optional["LocalNumaReserve"]:
        numbers = _syscall_numbers()
        node = cpu_numa_node()
        if numbers is None or node is None:
            logger.warning(
                f"{NUMA_RESERVE_ENV}: rank={rank}: no reserve (machine {platform.machine()}, "
                f"CPU affinity node {node})"
            )
            return None
        page = os.sysconf("SC_PAGE_SIZE")
        free = node_free_bytes(node)
        size = min(requested, free - _RESERVE_FLOOR_BYTES) // page * page
        if size <= 0:
            logger.warning(
                f"{NUMA_RESERVE_ENV}: rank={rank}: no reserve, node {node} has "
                f"{free / _GIB:.1f} GiB free"
            )
            return None
        libc = _libc()
        addr = libc.mmap(None, size, _PROT_READ_WRITE, _MAP_PRIVATE_ANONYMOUS_NORESERVE, -1, 0)
        if addr is None or addr == _MAP_FAILED:
            logger.warning(
                f"{NUMA_RESERVE_ENV}: rank={rank}: mmap failed: errno {ctypes.get_errno()}"
            )
            return None
        mask_words = node // 64 + 1
        mask = (ctypes.c_ulong * mask_words)()
        mask[node // 64] = 1 << (node % 64)
        ret = libc.syscall(
            ctypes.c_long(numbers[0]),
            ctypes.c_void_p(addr),
            ctypes.c_ulong(size),
            ctypes.c_long(_MPOL_BIND),
            mask,
            ctypes.c_ulong(mask_words * 64 + 1),
            ctypes.c_ulong(_MPOL_MF_STRICT),
        )
        if ret != 0:
            err = ctypes.get_errno()
            libc.munmap(ctypes.c_void_p(addr), size)
            logger.warning(f"{NUMA_RESERVE_ENV}: rank={rank}: mbind failed: errno {err}")
            return None
        if libc.madvise(ctypes.c_void_p(addr), size, _MADV_POPULATE_WRITE) != 0:
            err = ctypes.get_errno()
            if err not in (22, 38):  # EINVAL / ENOSYS: no MADV_POPULATE_WRITE, touch instead.
                libc.munmap(ctypes.c_void_p(addr), size)
                logger.warning(f"{NUMA_RESERVE_ENV}: rank={rank}: populate failed: errno {err}")
                return None
            ctypes.memset(ctypes.c_void_p(addr), 0, size)
        reserve = cls(rank, node, addr, size, requested)
        logger.info(
            f"{NUMA_RESERVE_ENV}: rank={rank}: holding {size / _GIB:.1f} GiB on node {node} "
            f"(requested {requested / _GIB:.1f}) while the host tier is built; node free GiB "
            f"{_free_text()}; {_cgroup_memory_text()}"
        )
        return reserve

    def release(self) -> None:
        if self._addr is None:
            return
        self._libc.munmap(ctypes.c_void_p(self._addr), self.size)
        self._addr = None
        logger.info(
            f"{NUMA_RESERVE_ENV}: rank={self.rank}: released {self.size / _GIB:.1f} GiB on node "
            f"{self.node} after {time.monotonic() - self._start:.1f} s; node free GiB {_free_text()}; "
            f"{_cgroup_memory_text()}"
        )


class LocalNumaBind:
    """``MPOL_BIND`` of the calling thread to one node while the host tier is built.

    Threads the build starts inherit the policy, so the tier's prefault places every page on
    the node. ``release`` restores the thread's previous policy.
    """

    def __init__(self, rank: int, node: int, prev_mode: int, prev_mask, mask_bits: int):
        self.rank = rank
        self.node = node
        self._prev_mode = prev_mode
        self._prev_mask = prev_mask
        self._mask_bits = mask_bits
        self._start = time.monotonic()
        self._active = True

    @classmethod
    def acquire(cls, rank: int, host_quota: Optional[int]) -> Optional["LocalNumaBind"]:
        numbers = _syscall_numbers()
        gpu_node = gpu_numa_node()
        cpu_node = cpu_numa_node()
        node = gpu_node if gpu_node is not None else cpu_node
        if numbers is None or node is None:
            logger.warning(
                f"{NUMA_BIND_ENV}: rank={rank}: no bind (machine {platform.machine()}, GPU node "
                f"{gpu_node}, CPU affinity node {cpu_node})"
            )
            return None
        info = node_meminfo_bytes(node)
        avail = info.get("MemFree", 0) + max(0, info.get("FilePages", 0) - info.get("Shmem", 0))
        ranks = max(1, _gpus_on_node(node))
        peer, peer_source = _peer_host_tier_bytes(rank, host_quota or 0)
        need = (host_quota or 0) + peer * (ranks - 1) + _BIND_FLOOR_BYTES
        if not host_quota or avail < need:
            logger.warning(
                f"{NUMA_BIND_ENV}: rank={rank}: no bind to node {node}: host quota "
                f"{(host_quota or 0) / _GIB:.1f} GiB + {ranks - 1} x peer {peer / _GIB:.1f} GiB "
                f"({peer_source}) + floor needs {need / _GIB:.1f} GiB, "
                f"node free + reclaimable file {avail / _GIB:.1f} GiB"
            )
            return None
        libc = _libc()
        mask_words = max(node // 64 + 1, 16)
        mask_bits = mask_words * 64
        prev_mode = ctypes.c_int(0)
        prev_mask = (ctypes.c_ulong * mask_words)()
        if (
            libc.syscall(
                ctypes.c_long(numbers[2]),
                ctypes.byref(prev_mode),
                prev_mask,
                ctypes.c_ulong(mask_bits),
                ctypes.c_void_p(0),
                ctypes.c_ulong(0),
            )
            != 0
        ):
            logger.warning(
                f"{NUMA_BIND_ENV}: rank={rank}: get_mempolicy failed: errno {ctypes.get_errno()}"
            )
            return None
        mask = (ctypes.c_ulong * mask_words)()
        mask[node // 64] = 1 << (node % 64)
        if (
            libc.syscall(
                ctypes.c_long(numbers[3]),
                ctypes.c_long(_MPOL_BIND),
                mask,
                ctypes.c_ulong(mask_bits + 1),
            )
            != 0
        ):
            logger.warning(
                f"{NUMA_BIND_ENV}: rank={rank}: set_mempolicy(MPOL_BIND, node {node}) failed: "
                f"errno {ctypes.get_errno()}"
            )
            return None
        logger.info(
            f"{NUMA_BIND_ENV}: rank={rank}: host-tier build bound to node {node} (GPU node "
            f"{gpu_node}, CPU affinity node {cpu_node}, previous mode {prev_mode.value}); host quota "
            f"{host_quota / _GIB:.1f} GiB + {ranks - 1} x peer {peer / _GIB:.1f} GiB ({peer_source}) + "
            f"floor = {need / _GIB:.1f} GiB <= node free + "
            f"reclaimable file {avail / _GIB:.1f} GiB; node free GiB {_free_text()}"
        )
        return cls(rank, node, prev_mode.value, prev_mask, mask_bits)

    def release(self) -> None:
        if not self._active:
            return
        self._active = False
        numbers = _syscall_numbers()
        libc = _libc()
        if self._prev_mode == _MPOL_DEFAULT:
            ret = libc.syscall(
                ctypes.c_long(numbers[3]),
                ctypes.c_long(_MPOL_DEFAULT),
                ctypes.c_void_p(0),
                ctypes.c_ulong(0),
            )
        else:
            ret = libc.syscall(
                ctypes.c_long(numbers[3]),
                ctypes.c_long(self._prev_mode),
                self._prev_mask,
                ctypes.c_ulong(self._mask_bits + 1),
            )
        if ret != 0:
            logger.warning(
                f"{NUMA_BIND_ENV}: rank={self.rank}: restoring mode {self._prev_mode} failed: "
                f"errno {ctypes.get_errno()}"
            )
        logger.info(
            f"{NUMA_BIND_ENV}: rank={self.rank}: unbound from node {self.node} after "
            f"{time.monotonic() - self._start:.1f} s (mode {self._prev_mode} restored); node free GiB "
            f"{_free_text()}"
        )


class HostTierPlacement:
    """The reserve and the bind held around one host-tier build; ``release`` drops both."""

    def __init__(self, reserve: Optional[LocalNumaReserve], bind: Optional[LocalNumaBind]):
        self.reserve = reserve
        self.bind = bind

    def release(self) -> None:
        if self.reserve is not None:
            self.reserve.release()
        if self.bind is not None:
            self.bind.release()


def _caller_host_quota() -> Optional[int]:
    """Return ``host_quota`` of the KV cache manager v2 frame that builds the host tier, if any."""
    frame = sys._getframe(2)
    quota = frame.f_locals.get("host_quota") if frame is not None else None
    return int(quota) if isinstance(quota, (int, float)) and quota > 0 else None


def acquire_numa_reserve(rank: int) -> Optional[HostTierPlacement]:
    """Hold the reserve of ``TRTLLM_KV_HOST_TIER_NUMA_RESERVE_GIB`` for this rank's NUMA node and
    the bind of ``TRTLLM_KV_HOST_TIER_NUMA_BIND``; None when neither applies."""
    reserve = None
    node = cpu_numa_node()
    requested = numa_reserve_bytes(node)
    if requested > 0:
        reserve = LocalNumaReserve.acquire(rank, requested)
    elif _numa_reserve_spec():
        logger.info(
            f"{NUMA_RESERVE_ENV}: rank={rank}: no reserve for CPU affinity node {node} "
            f"({os.environ.get(NUMA_RESERVE_ENV, '')!r} does not list it)"
        )
    bind = LocalNumaBind.acquire(rank, _caller_host_quota()) if numa_bind_enabled() else None
    if reserve is None and bind is None:
        return None
    return HostTierPlacement(reserve, bind)


def page_nodes(addresses: List[int]) -> List[int]:
    """Return the NUMA node of each resident page (``move_pages`` query), or a negative errno."""
    numbers = _syscall_numbers()
    if numbers is None or not addresses:
        return [-38] * len(addresses)
    libc = _libc()
    out: List[int] = []
    batch = 16384
    for i in range(0, len(addresses), batch):
        chunk = addresses[i : i + batch]
        pages = (ctypes.c_void_p * len(chunk))(*chunk)
        status = (ctypes.c_int * len(chunk))()
        ret = libc.syscall(
            ctypes.c_long(numbers[1]),
            ctypes.c_int(0),
            ctypes.c_ulong(len(chunk)),
            pages,
            None,
            status,
            ctypes.c_int(0),
        )
        if ret < 0:
            out.extend([-ctypes.get_errno()] * len(chunk))
        else:
            out.extend(status)
    return out


def numa_census(
    before: List[AddressRange], rank: int, exclude: Iterable[Tuple[int, int]] = ()
) -> Dict[int, float]:
    """Log and return GiB per NUMA node of the anonymous mappings that are not in ``before``.

    One page per 2 MiB is sampled; key -1 counts samples that are not resident or not resolvable.
    """
    known = set(before)
    excluded = [(base, base + size) for base, size in exclude]
    targets = [
        r
        for r in anonymous_mappings()
        if r not in known and not any(r[0] < end and begin < r[1] for begin, end in excluded)
    ]
    addresses = [a for begin, end in targets for a in range(begin, end, _CENSUS_STEP_BYTES)]
    per_node: Dict[int, float] = {}
    for node in page_nodes(addresses):
        key = node if node >= 0 else -1
        per_node[key] = per_node.get(key, 0.0) + _CENSUS_STEP_BYTES / _GIB
    total = sum(end - begin for begin, end in targets) / _GIB
    placed = " ".join(
        f"{'unresolved' if k < 0 else f'node{k}'}={v:.1f}" for k, v in sorted(per_node.items())
    )
    logger.info(
        f"{NUMA_RESERVE_ENV}: rank={rank} cpu_node={cpu_numa_node()}: {len(targets)} new host "
        f"mappings ({total:.1f} GiB): GiB by node {placed or '-'}; node free GiB {_free_text()}; "
        f"{_cgroup_memory_text()}"
    )
    return per_node


if numa_bind_enabled():
    _record_stage_plans()
