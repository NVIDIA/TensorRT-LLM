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

None needs privileges. Failures are logged and otherwise ignored.
"""

import ctypes
import os
import platform
import time
from typing import Dict, Iterable, List, Optional, Tuple

from tensorrt_llm.logger import logger

DROP_PAGE_CACHE_ENV = "TRTLLM_KV_HOST_TIER_DROP_PAGE_CACHE"
COLLAPSE_ENV = "TRTLLM_KV_HOST_TIER_COLLAPSE"
ESTIMATION_FINAL_SIZE_ENV = "TRTLLM_KV_HOST_TIER_ESTIMATION_FINAL_SIZE"
NUMA_RESERVE_ENV = "TRTLLM_KV_HOST_TIER_NUMA_RESERVE_GIB"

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
# mbind and move_pages system call numbers per architecture (asm-generic for aarch64).
_SYSCALLS = {"aarch64": (235, 239), "x86_64": (237, 279)}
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


def numa_reserve_enabled() -> bool:
    return bool(_numa_reserve_spec())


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


def acquire_numa_reserve(rank: int) -> Optional[LocalNumaReserve]:
    """Hold the reserve that ``TRTLLM_KV_HOST_TIER_NUMA_RESERVE_GIB`` gives this rank's NUMA node."""
    node = cpu_numa_node()
    requested = numa_reserve_bytes(node)
    if requested <= 0:
        logger.info(
            f"{NUMA_RESERVE_ENV}: rank={rank}: no reserve for CPU affinity node {node} "
            f"({os.environ.get(NUMA_RESERVE_ENV, '')!r} does not list it)"
        )
        return None
    return LocalNumaReserve.acquire(rank, requested)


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
