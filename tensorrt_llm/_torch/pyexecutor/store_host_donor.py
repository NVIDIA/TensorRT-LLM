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
"""Lend host memory to a Mooncake store pool from inside the worker.

A server that holds no KV connector (typically a disaggregated generation
server) can still contribute host DRAM to the pool its context servers use.
Configured by ``store_host_donor`` in the LLM args, so it works the same under
``trtllm-serve`` and under any frontend that builds a ``PyExecutor``::

    store_host_donor:
      startup_size_per_node: 512GiB    # mounted while the model loads
      late_size_per_node: 64GiB        # mounted after warmup
      # master: host:port or file://<manifest>  # default: $MOONCAKE_MASTER

Each server splits the per-node sizes evenly over the node's CPU NUMA nodes
("sockets") and its own ranks there, so every server on a node lends them.
One of its ranks per socket owns that socket's share: it opens a Mooncake
client whose segment memory is bound to the socket (``MPOL_BIND`` on the
registering thread, which Mooncake honours when it places the segment; in a
container this needs ``--cap-add SYS_NICE``) and keeps it until the executor
shuts down. Only rdma and nvlink pools are joined: a tcp segment is committed
only when the pool writes it, so no room check before registration could hold. No KV
cache is registered, so a connector-free server stays connector-free, and a
server that also runs the ``mooncake-store`` connector keeps its connector
client separate.

With ``protocol: nvlink`` every share is lent as EGM segments over NVLink,
each its own client (see `latch_egm_environment`). The optional
``hbm_lend_size_per_gpu`` also lends GPU memory (see `store_hbm_lend`).

Timing:

* startup portion: registered on a background thread from the moment the
  executor's process group exists, overlapping model load. It is joined
  before the KV connector and the KV cache size host memory, so a failure
  fails executor creation.
* late portion: registered after the final executor finished warmup (all CUDA
  graphs captured) on every rank. With ``late_delay_seconds == 0`` it is
  registered before the worker loop starts; otherwise a background thread
  registers it that many seconds after the worker started.

``late_size_per_node: auto`` sizes the late portion per GPU from a planned
host memory budget instead (``late_auto``)::

    late_size_per_node: auto
    late_auto:
      host_budget_per_gpu: 256GiB       # store + process one GPU may hold
      store_per_gpu: 192GiB             # the KV connector's segment
      process_peak_per_gpu: 24GiB       # nodes without the frontend
      head_process_peak_per_gpu: 48GiB  # the head (frontend) node

Each GPU then lends ``max(0, budget - store - peak - margin - startup)``, with
the head node's peak where the pool master runs (or on ``head_hosts``), cut to
what the job's memory bound leaves and rounded down per NUMA node. The bound is
the cgroup v2 limit above the process and ``late_auto.job_memory_limit``
(checked against the node's host memory in use); with neither, the donor
refuses to start. A node whose role cannot be determined is sized as a head node. The computed size is logged as
one ``STORE_HOST_DONOR_LATE_AUTO`` line per rank.

``late_size_per_node: auto`` with ``late_measured`` (for example
``buffer_per_gpu: 36GiB``) lends measured memory instead of planned peaks: after
warmup (a context server also waits for its first request) a background thread
lends ``budget - usage - buffer`` every few minutes (see `measured_lend`) and
logs one ``STORE_HOST_DONOR_AUTO_LEND`` or ``_AUTO_HOLD`` line per pass. The
donors of a node split its budget through a registry beside the node lock.
Lent memory is not taken back.

Every registration logs one ``STORE_HOST_DONOR_REGISTERED`` line and every
release one ``STORE_HOST_DONOR_RETIRED`` line.
``TLLM_DISABLE_STORE_HOST_DONOR=1`` turns the feature off.

Every donor on a node takes one lock around its room check and allocation.
It lives in ``/dev/shm`` by default; donors whose containers do not share
that mount name a shared directory with ``TLLM_STORE_HOST_DONOR_LOCK_DIR``,
which a ``late_auto.job_memory_limit`` (a host-wide bound) and
``late_measured`` (whose donors share a registry beside the lock) require.

``protocol: nvlink`` runs the whole store over NVLink with EGM (host memory
the GPUs reach through NVLink-C2C and the NVLink fabric) instead of RDMA.
Every share, every late lend and the KV connector's own segment then
becomes a separate Mooncake client that allocates its segment as EGM on one
NUMA node (``enable_egm_store_pool``), its size rounded down to whole GiB. A
segment set up without being charged to the job cgroup
(``STORE_EGM_UNCHARGED``) stops further lending only under
``late_size_per_node: auto``, whose size comes from that cgroup; a fixed late
size is lent in full.

``ssd_tier`` gives every EGM owner an SSD tier under a node-local root, in
proportion to its DRAM segment (see `reserve_ssd_capacity`). It needs a
Mooncake build whose ``setup`` takes ``enable_ssd_offload``,
``ssd_offload_path`` and ``ssd_egm_capacity_bytes``. A startup owner that gets
no SSD tier fails startup; a late one is not lent.
"""

import atexit
import contextlib
import ctypes
import errno
import functools
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import stat
import subprocess  # nosec B404 - scontrol reads the job's end time
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field, replace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from tensorrt_llm.logger import logger

from .store_hbm_lend import StoreHbmLend, hbm_lend_binding_check

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import StoreHostDonorConfig

__all__ = [
    "DISABLE_ENV",
    "EGM_PROTOCOL",
    "EGM_TAG",
    "MASTER_ENV",
    "DonorShare",
    "EgmSetupError",
    "LateAuto",
    "MeasuredAuto",
    "StoreHostDonor",
    "active_donor",
    "adopt_store_segment",
    "check_store_pool",
    "cgroup_memory",
    "egm_lending_stopped",
    "egm_segment_bytes",
    "egm_setup_config",
    "egm_wheel_check",
    "close_active_donor",
    "cpu_numa_nodes",
    "head_node_role",
    "late_auto_per_gpu",
    "latch_egm_environment",
    "measured_lend",
    "node_numa_disagreement",
    "plan_shares",
    "pool_declarations",
    "PoolSettings",
    "ProtocolDeclarationError",
    "host_used_bytes",
    "resolve_master",
    "resolve_pool_settings",
    "start_store_host_donor",
]

#: Set to 1 to ignore ``store_host_donor``.
DISABLE_ENV = "TLLM_DISABLE_STORE_HOST_DONOR"
#: Where a launcher that runs a Mooncake master publishes its ``host:port`` to
#: the workers.
MASTER_ENV = "MOONCAKE_MASTER"
#: Mooncake's own client-config variable; its ``master_server_address`` is the
#: last fallback.
CONFIG_PATH_ENV = "MOONCAKE_CONFIG_PATH"
METADATA_SERVER = "P2PHANDSHAKE"
LOG_TAG = "STORE_HOST_DONOR"

_GIB = 1 << 30
#: Mooncake 0.3.14 rounds every mounted segment up to whole 16 MiB slabs
#: (``Slab::kSize`` in mooncake-store).
SLAB_BYTES = 16 << 20


def slab_rounded(size: int) -> int:
    """The bytes Mooncake charges for a ``size``-byte segment."""
    return -(-size // SLAB_BYTES) * SLAB_BYTES


def largest_granule_multiple(budget: int, granularity: int) -> int:
    """The largest multiple of ``granularity`` whose slab-rounded charge fits ``budget``.

    It is 0 when that multiple is under one slab: a new client's ``setup``
    refuses a positive segment smaller than a slab.
    """
    fit = max(0, budget) // granularity * granularity
    # Rounding adds less than one slab, so this steps back at most a slab's worth.
    while fit > 0 and slab_rounded(fit) > budget:
        fit -= granularity
    return fit if fit >= SLAB_BYTES else 0


def smallest_share(granularity: int) -> int:
    """The charge of the smallest share Mooncake accepts: whole granules, at least a slab."""
    return slab_rounded(-(-SLAB_BYTES // granularity) * granularity)


#: Kept free on a socket beyond the share, so a bound allocation is refused
#: here instead of invoking the OOM killer inside the bound node.
NODE_HEADROOM_BYTES = 1 << 30
# Node-local lock that serializes the room check and the allocation of every
# owner on a node, so two owners never both count the same room. Every account
# shares it: the directory is sticky like /tmp, so no account can swap the file.
NODE_LOCK_DIR = "/dev/shm/trtllm-store-host-donor"  # nosec B108
NODE_LOCK_NAME = "node.lock"
NODE_LOCK_PATH = os.path.join(NODE_LOCK_DIR, NODE_LOCK_NAME)
#: A directory every donor on the host opens, for donors whose containers do
#: not share /dev/shm. It must exist; nothing falls back from it.
NODE_LOCK_DIR_ENV = "TLLM_STORE_HOST_DONOR_LOCK_DIR"
_DEFAULT_LOCK = object()
#: Seconds `close` waits for a registration still in flight, and the longest
#: one holder may keep the node lock before a waiter gives up.
JOIN_TIMEOUT_S = 900.0
#: Seconds `wait_startup` waits for the startup registrations by default, and
#: `register_late` lets one late setup or mount run with the node lock held. A
#: native call that never returns then fails this rank, and the vote fails the
#: others, instead of holding every rank in the collective.
STARTUP_TIMEOUT_S = 3600.0
_LOCK_POLL_S = 0.2
# Fits of an AUTO late share before it is skipped while room keeps dropping.
_LATE_FIT_ATTEMPTS = 3
_LOCK_LOG_S = 30.0
# Seconds shutdown waits for the node lock to remove the lending permit files.
_PERMIT_RELEASE_WAIT_S = 30.0


class _Stopped(Exception):
    """The donor was closed while a registration waited; not a failure."""


class _Deadline(threading.Event):
    """A stop event for `node_lock` that is set once ``seconds`` have passed."""

    def __init__(self, seconds: float):
        super().__init__()
        self._end = time.monotonic() + seconds

    def wait(self, timeout: Optional[float] = None) -> bool:
        left = self._end - time.monotonic()
        if left <= 0:
            self.set()
        return super().wait(left if timeout is None else min(timeout, max(left, 0.0)))


class _NoRoom(RuntimeError):
    """The NUMA node or the job cgroup cannot back an allocation right now."""


_MPOL_BIND = 2
_MPOL_MODE_MASK = 0xFF
#: (set_mempolicy, get_mempolicy) syscall numbers.
_SYSCALLS = {"aarch64": (237, 236), "x86_64": (238, 239)}
_MASK_WORDS = 16  # 1024 NUMA node ids


# --------------------------------------------------------------------------
# Topology and plan
# --------------------------------------------------------------------------


def _parse_cpulist(text: str) -> List[int]:
    nodes: List[int] = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            nodes.extend(range(int(lo), int(hi) + 1))
        else:
            nodes.append(int(part))
    return nodes


def _allowed_mems(status_path: str = "/proc/self/status") -> Optional[List[int]]:
    try:
        with open(status_path) as handle:
            for line in handle:
                if line.startswith("Mems_allowed_list:"):
                    return _parse_cpulist(line.split(":", 1)[1])
    except OSError:
        return None
    return None


def cpu_numa_nodes(
    sysfs_root: str = "/sys/devices/system/node", status_path: str = "/proc/self/status"
) -> List[int]:
    """NUMA nodes that have CPUs and this process may allocate on.

    Memory-only nodes (GPU memory exposed as NUMA nodes on Grace systems,
    CXL expanders) have no CPUs and are not sockets, so they are skipped.
    """
    nodes = []
    try:
        names = os.listdir(sysfs_root)
    except OSError:
        names = []
    for name in names:
        if not name.startswith("node") or not name[4:].isdigit():
            continue
        try:
            with open(os.path.join(sysfs_root, name, "cpulist")) as handle:
                if _parse_cpulist(handle.read()):
                    nodes.append(int(name[4:]))
        except (OSError, ValueError):
            continue
    allowed = _allowed_mems(status_path)
    if allowed is not None:
        nodes = [node for node in nodes if node in allowed]
    return sorted(nodes)


@dataclass(frozen=True)
class DonorShare:
    """What one rank lends from one socket."""

    numa_node: int
    startup_bytes: int
    late_bytes: int


def node_numa_disagreement(peers: Sequence[Any], host: str) -> Optional[str]:
    """Why ranks on ``host`` cannot share one ownership plan, or None.

    ``peers`` holds every rank's ``(hostname, detected CPU NUMA nodes)``. Ranks
    confined to different NUMA nodes would each plan from their own list and
    disagree on which rank owns which socket.
    """
    seen = sorted({tuple(nodes) for name, nodes in peers if name == host and nodes is not None})
    if len(seen) > 1:
        return (
            f"store_host_donor: ranks on {host} see different CPU NUMA nodes "
            f"{[list(s) for s in seen]}; set store_host_donor.numa_nodes"
        )
    return None


def plan_shares(
    startup_per_node: int,
    late_per_node: int,
    numa_nodes: Sequence[int],
    local_rank: int,
    local_size: int,
) -> List[DonorShare]:
    """The shares this rank owns.

    Each node-level size is split evenly over ``numa_nodes``; socket ``k`` (in
    list order) is owned by local rank ``k * local_size // len(numa_nodes)``,
    the first rank of the contiguous block of ranks that sits on it when ranks
    fill sockets in order. With fewer ranks than sockets one rank owns several.
    """
    if not numa_nodes:
        raise ValueError("store_host_donor: no CPU NUMA node to place memory on")
    if len(set(numa_nodes)) != len(numa_nodes):
        raise ValueError(f"store_host_donor: duplicate NUMA nodes in {list(numa_nodes)}")
    if local_size < 1 or not 0 <= local_rank < local_size:
        raise ValueError(f"store_host_donor: bad local rank {local_rank} of {local_size}")
    count = len(numa_nodes)
    for name, size in (
        ("startup_size_per_node", startup_per_node),
        ("late_size_per_node", late_per_node),
    ):
        if size < 0:
            raise ValueError(f"store_host_donor.{name} must be nonnegative")
        if size % count:
            raise ValueError(
                f"store_host_donor.{name}={size} bytes does not split evenly over "
                f"{count} NUMA nodes {list(numa_nodes)}"
            )
        if 0 < size // count < SLAB_BYTES:
            raise ValueError(
                f"store_host_donor.{name}={size} bytes gives each of {count} NUMA nodes "
                f"{size // count} bytes; a share is 0 or at least {SLAB_BYTES} bytes "
                "(one Mooncake slab), the smallest segment Mooncake sets up"
            )
    shares = []
    for index, node in enumerate(numa_nodes):
        if index * local_size // count == local_rank:
            shares.append(
                DonorShare(
                    numa_node=node,
                    startup_bytes=startup_per_node // count,
                    late_bytes=late_per_node // count,
                )
            )
    return shares


@dataclass(frozen=True)
class LateAuto:
    """Byte values of ``store_host_donor.late_auto``."""

    host_budget_per_gpu: int
    store_per_gpu: int
    process_peak_per_gpu: int
    head_process_peak_per_gpu: int
    margin_per_gpu: int
    granularity: int
    head_hosts: Optional[Sequence[str]] = None
    job_memory_limit: Optional[int] = None


def late_auto_per_gpu(auto: LateAuto, head: bool) -> int:
    """Late bytes one GPU may lend: budget minus store, peak process memory
    and margin, never negative."""
    peak = auto.head_process_peak_per_gpu if head else auto.process_peak_per_gpu
    return max(0, auto.host_budget_per_gpu - auto.store_per_gpu - peak - auto.margin_per_gpu)


def head_node_role(
    master: str,
    head_hosts: Optional[Sequence[str]] = None,
    *,
    hostname: Optional[str] = None,
    route_to: Optional[Callable[[str], str]] = None,
    resolve: Optional[Callable[[str], List[str]]] = None,
) -> tuple:
    """Whether this node is a head node, and why.

    With ``head_hosts`` the host name decides (short or full name). Otherwise
    the node that runs the pool master is the head: the master's address is
    one of this node's own, i.e. the route to it leaves from it or it is a
    loopback address. When that cannot be determined the node counts as a head
    node, the smaller donation.
    """
    hostname = (socket.gethostname() if hostname is None else hostname).lower()
    if head_hosts:
        names = {hostname, hostname.split(".", 1)[0]}
        configured = {h.lower() for h in head_hosts}
        wanted = configured | {h.split(".", 1)[0] for h in configured}
        return bool(names & wanted), "head_hosts"
    if route_to is None:
        from .connectors.mooncake_store.config import local_address as route_to
    if resolve is None:

        def resolve(host: str) -> List[str]:
            return sorted({info[4][0] for info in socket.getaddrinfo(host, None)})

    host = master.rpartition(":")[0].strip("[]")
    try:
        addresses = resolve(host)
        local = route_to(master)
    except (OSError, ValueError) as error:
        return True, f"unknown ({type(error).__name__}: {error}); sized as head"
    if not addresses:
        return True, "unknown (master did not resolve); sized as head"
    if any(a.startswith("127.") or a == "::1" for a in addresses):
        return True, "master is loopback"
    # The route probe is IPv4 only, so only IPv4 addresses can be matched.
    addresses = [a for a in addresses if ":" not in a]
    if not addresses:
        return True, "unknown (master has no IPv4 address); sized as head"
    if local in addresses:
        return True, f"master {host} is local ({local})"
    return False, f"master {host} is remote (local {local})"


def _cgroup_nonfile(directory: str) -> int:
    """Usage of one cgroup that page-cache reclaim cannot free: anonymous,
    kernel and shared memory (``memory.stat`` counts shmem inside ``file``)
    and unevictable (for example mlocked) pages."""
    with open(os.path.join(directory, "memory.current")) as handle:
        current = int(handle.read().strip())
    with open(os.path.join(directory, "memory.stat")) as handle:
        stat = dict(line.split() for line in handle if len(line.split()) == 2)
    if "file" not in stat or "shmem" not in stat:
        raise ValueError("memory.stat lacks file/shmem")
    reclaimable = int(stat["file"]) - int(stat["shmem"]) - int(stat.get("unevictable", 0))
    return current - max(0, reclaimable)


def cgroup_memory(
    proc_cgroup: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup"
) -> Dict[str, Any]:
    """The binding cgroup v2 memory limit above this process.

    Every ancestor with a finite ``memory.max`` is checked, and the one with
    the least room (limit minus usage that reclaim cannot free) binds: a
    parent with a larger limit can still have less room left than its child.
    Returns that cgroup's ``limit`` and ``nonfile`` usage, so that
    ``limit - nonfile`` is the room. ``{"limit": None, ...}`` when no cgroup
    v2 limit is set; ``nonfile`` is None when any limited cgroup's usage is
    unreadable, and ``path`` then names the cgroup that could not be read.
    """
    out: Dict[str, Any] = {"limit": None, "nonfile": None, "path": None}
    try:
        with open(proc_cgroup) as handle:
            path = next(
                (line.strip().split("::", 1)[1] for line in handle if line.startswith("0::")), None
            )
    except OSError:
        return out
    if path is None:
        return out
    limited = []
    parts = [p for p in path.split("/") if p]
    for depth in range(len(parts), -1, -1):
        directory = os.path.join(root, *parts[:depth])
        try:
            with open(os.path.join(directory, "memory.max")) as handle:
                text = handle.read().strip()
        except OSError:
            continue
        if text.isdigit():
            limited.append((int(text), directory))
    if not limited:
        return out
    levels = []
    for limit, directory in limited:
        try:
            levels.append((limit, directory, _cgroup_nonfile(directory)))
        except (OSError, ValueError):
            # Unknown usage at any limited level: report the tightest limit
            # and the cgroup that could not be read.
            out["limit"], out["path"] = min(limited)[0], directory
            return out
    limit, directory, nonfile = min(levels, key=lambda level: level[0] - level[2])
    out.update(limit=limit, path=directory, nonfile=nonfile)
    return out


def _segment_name(store: Any, hostname: str) -> str:
    """The name the store gave this client's segment, else ``hostname``.

    Never raises: it runs between a successful setup and the registration that
    makes the client releasable.
    """
    get_hostname = getattr(store, "get_hostname", None)
    if callable(get_hostname):
        try:
            return str(get_hostname())
        except Exception:  # noqa: BLE001 - the name is informational
            pass
    return hostname


def host_used_bytes(sysfs_root: str = "/sys/devices/system/node") -> Optional[int]:
    """Host memory in use on the node that reclaim cannot free, or None.

    Summed over NUMA nodes: a node with CPUs counts all it cannot free, and a
    memory-only node (GPU memory on Grace systems, CXL) counts only the host
    pages placed there (``AnonPages + Shmem``), not the device memory the
    driver holds. sysfs is not namespaced, so inside a container this still
    counts every process on the node and errs toward lending less.
    """
    try:
        names = [n for n in os.listdir(sysfs_root) if n.startswith("node") and n[4:].isdigit()]
    except OSError:
        return None
    used, cpu_nodes = 0, 0
    for name in names:
        try:
            with open(os.path.join(sysfs_root, name, "cpulist")) as handle:
                has_cpus = bool(_parse_cpulist(handle.read()))
        except (OSError, ValueError):
            return None
        info = node_meminfo(int(name[4:]), sysfs_root)
        if has_cpus:
            obtainable = node_obtainable_bytes(info)
            if "MemTotal" not in info or obtainable is None:
                return None
            used += max(0, info["MemTotal"] - obtainable)
            cpu_nodes += 1
        elif "AnonPages" in info and "Shmem" in info:
            used += info["AnonPages"] + info["Shmem"]
        else:
            return None
    return used if cpu_nodes else None


def _default_job_memory() -> Dict[str, Any]:
    return dict(cgroup_memory(), host_used=host_used_bytes())


@dataclass
class _JobBound:
    """The room an AUTO late size is checked against."""

    #: Smallest (limit - usage) over the bounds that apply; None when no bound
    #: applies or one's usage is unreadable.
    room: Optional[int]
    #: Some bound applies (a cgroup limit or a configured job limit).
    limited: bool
    #: What could not be read, when ``limited`` and ``room`` is None.
    unreadable: Optional[str]
    record: Dict[str, Any]


def _job_bound(job: Mapping[str, Any], configured: Optional[int]) -> _JobBound:
    """The bounds an AUTO late size must fit under.

    The observed cgroup limit is checked against that cgroup's usage, and a
    configured ``job_memory_limit`` against the node's host memory in use
    (`host_used_bytes`): a per-task cgroup under srun holds this rank only,
    while the job limit covers the whole node.
    """
    observed, nonfile, host_used = job.get("limit"), job.get("nonfile"), job.get("host_used")
    record = {
        "job_limit_observed": observed,
        "job_nonfile_now": nonfile,
        "job_limit_configured": configured,
        "host_used_now": host_used,
    }
    rooms, unreadable = [], None
    if observed is not None:
        if nonfile is None:
            unreadable = f"the usage of memory cgroup {job.get('path')}"
        else:
            rooms.append(observed - nonfile)
    if configured is not None:
        if host_used is None:
            unreadable = unreadable or "the node's host memory usage (NUMA node meminfo)"
        else:
            rooms.append(configured - host_used)
    limited = observed is not None or configured is not None
    room = min(rooms) if rooms and unreadable is None else None
    record["job_room_raw"] = room
    return _JobBound(room=room, limited=limited, unreadable=unreadable, record=record)


@dataclass
class PoolSettings:
    """What this donor must agree on with the rest of the pool."""

    master: str
    metadata_server: str = METADATA_SERVER
    protocol: str = "rdma"
    source: str = ""
    #: Each protocol the pool's manifest or config file names, with the
    #: file that names it; a bare ``host:port`` names none.
    declared_protocols: Tuple[Tuple[str, str], ...] = ()


class ProtocolDeclarationError(ValueError):
    """A Mooncake client config whose ``protocol_declared`` is not a boolean."""


def _declared_protocol(document: Mapping[str, Any], source: str) -> Optional[str]:
    """The protocol a Mooncake client config names, or None.

    A config the KV connector rendered from a pool that named none carries
    the default, ``rdma``, with ``protocol_declared: false``.
    """
    protocol = document.get("protocol")
    marker = document.get("protocol_declared", True)
    if not isinstance(marker, bool):
        raise ProtocolDeclarationError(
            f"{LOG_TAG}: protocol_declared in {source} must be true or false"
        )
    if not protocol or (not marker and protocol == "rdma"):
        return None
    return str(protocol)


def resolve_pool_settings(
    configured: Optional[str],
    environ: Optional[Mapping[str, str]] = None,
    resolve_pool: Optional[Callable[[str, float], Any]] = None,
    timeout: float = 60.0,
) -> PoolSettings:
    """The pool to join: config, then ``$MOONCAKE_MASTER``, then
    ``$MOONCAKE_CONFIG_PATH``.

    A ``file://<manifest>`` (as ``mooncake_store.pool`` takes) supplies the
    master, metadata server and protocol the pool published; the config file
    supplies its own; a bare ``host:port`` takes the defaults, as the
    connector's bare form does. A manifest is waited for up to ``timeout``
    seconds (``store_host_donor.master_timeout``).
    """
    environ = os.environ if environ is None else environ
    candidates: List[tuple] = [
        ("store_host_donor.master", configured, None),
        (MASTER_ENV, environ.get(MASTER_ENV), None),
    ]
    path = environ.get(CONFIG_PATH_ENV)
    if path and not any(value for _, value, _ in candidates):
        try:
            with open(path) as handle:
                document = json.load(handle)
            if not isinstance(document, dict):
                raise ValueError(f"top-level value is {type(document).__name__}, not an object")
            candidates.append((path, document.get("master_server_address"), document))
        except (OSError, ValueError) as error:
            logger.warning(f"{LOG_TAG}: cannot read {CONFIG_PATH_ENV}={path}: {error}")
    for source, value, document in candidates:
        if not value:
            continue
        value = str(value)
        if value.startswith("file://"):
            if resolve_pool is None:
                from .connectors.mooncake_store.master import resolve_pool
            try:
                manifest = resolve_pool(value, timeout)
            except TimeoutError as error:
                if error.errno is not None:  # ETIMEDOUT from a network filesystem
                    raise
                raise TimeoutError(
                    f"{LOG_TAG}: no pool manifest at {value} within {timeout:g} s; start "
                    "the pool's master, or raise store_host_donor.master_timeout if it "
                    "is only slow to start"
                ) from None
            declared = (
                [(manifest.protocol, value)] if getattr(manifest, "protocol_declared", True) else []
            )
            # A config file that names the manifest can declare one too.
            named = None if document is None else _declared_protocol(document, source)
            if named is not None:
                declared.append((named, source))
            return PoolSettings(
                master=manifest.master_server_address,
                metadata_server=manifest.metadata_server,
                protocol=declared[0][0] if declared else manifest.protocol,
                source=value,
                declared_protocols=tuple(declared),
            )
        host, separator, port = value.rpartition(":")
        if not separator or not host or not port.isdigit():
            raise ValueError(
                f"{LOG_TAG}: master {value!r} from {source} is neither host:port "
                "nor file://<manifest>"
            )
        settings = PoolSettings(master=value, source=source)
        if document is not None:
            settings.metadata_server = str(document.get("metadata_server") or METADATA_SERVER)
            settings.protocol = str(document.get("protocol") or "rdma")
            named = _declared_protocol(document, source)
            settings.declared_protocols = () if named is None else ((named, source),)
        return settings
    raise ValueError(
        "store_host_donor needs the Mooncake master: set store_host_donor.master, "
        f"or export {MASTER_ENV}=host:port (or {CONFIG_PATH_ENV}) for the workers."
    )


def pool_declarations(
    configured: Optional[str], environ: Mapping[str, str], master: str
) -> List[Tuple[str, str]]:
    """Every protocol declared for the pool at ``master``, with where it is declared.

    `resolve_pool_settings` takes the first source that names a pool; the
    others can name the same pool and declare its protocol too, as the KV
    connector of this server reads ``$MOONCAKE_CONFIG_PATH``. Each source is
    read once, without waiting: a ``file://`` manifest that is not there yet,
    or a file that cannot be read, counts nothing. A source counts only when
    it reaches ``master``, and only then is its declaration checked, so the
    config of another pool never fails this one.
    """
    declared: List[Tuple[str, str]] = []

    def add(protocol: Optional[str], where: str) -> None:
        if protocol is not None and (protocol, where) not in declared:
            declared.append((protocol, where))

    def manifest_now(value: str) -> Optional[Any]:
        """The manifest a ``file://`` value names, if it is readable now."""
        from .connectors.mooncake_store.master import POOL_FILE_SCHEME, PoolManifest

        path = value[len(POOL_FILE_SCHEME) :]
        try:
            with open(path) as handle:
                return PoolManifest.from_json(json.load(handle), path)
        except (OSError, ValueError, TypeError, AttributeError):
            return None

    def reach(value: Optional[str]) -> Tuple[Optional[str], Optional[Any]]:
        """The master ``value`` names, and the manifest it reads it from."""
        if not value:
            return None, None
        value = str(value)
        if value.startswith("file://"):
            manifest = manifest_now(value)
            return (None, None) if manifest is None else (manifest.master_server_address, manifest)
        return value, None

    for value in (configured, environ.get(MASTER_ENV)):
        reached, manifest = reach(value)
        if reached is not None and manifest is not None and _same_master(reached, master):
            if getattr(manifest, "protocol_declared", True):
                add(manifest.protocol, str(value))
    path = environ.get(CONFIG_PATH_ENV)
    if path:
        try:
            with open(path) as handle:
                document = json.load(handle)
        except (OSError, ValueError):
            document = None
        if isinstance(document, dict):
            value = document.get("master_server_address")
            reached, manifest = reach(value)
            if reached is not None and _same_master(reached, master):
                if manifest is not None and getattr(manifest, "protocol_declared", True):
                    add(manifest.protocol, str(value))
                add(_declared_protocol(document, path), path)
    return declared


def _same_master(a: str, b: str) -> bool:
    """Whether two ``host:port`` strings name the same master.

    Host names compare without case; otherwise the ports must match and the
    hosts must resolve to a common address. A host that does not resolve
    matches only itself.
    """
    if a.lower() == b.lower():
        return True
    host_a, _, port_a = a.rpartition(":")
    host_b, _, port_b = b.rpartition(":")
    if not (port_a.isdigit() and port_b.isdigit()) or int(port_a) != int(port_b):
        return False

    def addresses(host: str) -> Set[str]:
        try:
            return {info[4][0] for info in socket.getaddrinfo(host.strip("[]"), None)}
        except (OSError, UnicodeError):
            return set()

    return bool(addresses(host_a) & addresses(host_b))


def resolve_master(configured: Optional[str], environ: Optional[Mapping[str, str]] = None) -> str:
    """The master's ``host:port``; see `resolve_pool_settings`."""
    return resolve_pool_settings(configured, environ).master


# --------------------------------------------------------------------------
# NUMA memory policy of the registering thread
# --------------------------------------------------------------------------


class _MemPolicy:
    """set_mempolicy/get_mempolicy through libc; per thread."""

    def __init__(self) -> None:
        numbers = _SYSCALLS.get(platform.machine())
        if numbers is None:
            raise OSError(f"{LOG_TAG}: no mempolicy syscall table for {platform.machine()}")
        self._set_nr, self._get_nr = numbers
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._libc.syscall.restype = ctypes.c_long

    def bind(self, node: int) -> None:
        mask = (ctypes.c_ulong * _MASK_WORDS)()
        width = ctypes.sizeof(ctypes.c_ulong) * 8
        mask[node // width] |= 1 << (node % width)
        if (
            self._libc.syscall(
                self._set_nr,
                ctypes.c_int(_MPOL_BIND),
                mask,
                ctypes.c_ulong(_MASK_WORDS * width + 1),
            )
            != 0
        ):
            code = ctypes.get_errno()
            raise OSError(
                code, f"{LOG_TAG}: set_mempolicy(MPOL_BIND, node {node}): {os.strerror(code)}"
            )

    def current(self) -> tuple:
        mode = ctypes.c_int()
        mask = (ctypes.c_ulong * _MASK_WORDS)()
        width = ctypes.sizeof(ctypes.c_ulong) * 8
        if (
            self._libc.syscall(
                self._get_nr,
                ctypes.byref(mode),
                mask,
                ctypes.c_ulong(_MASK_WORDS * width),
                None,
                ctypes.c_ulong(0),
            )
            != 0
        ):
            code = ctypes.get_errno()
            raise OSError(code, f"{LOG_TAG}: get_mempolicy: {os.strerror(code)}")
        nodes = [n for n in range(_MASK_WORDS * width) if mask[n // width] & (1 << (n % width))]
        return mode.value & _MPOL_MODE_MASK, nodes


def _bind_current_thread(node: int, policy: Optional[_MemPolicy] = None) -> None:
    policy = policy or _MemPolicy()
    policy.bind(node)
    mode, nodes = policy.current()
    if mode != _MPOL_BIND or nodes != [node]:
        raise RuntimeError(
            f"{LOG_TAG}: thread policy is mode {mode} nodes {nodes}, expected MPOL_BIND [{node}]"
        )


def node_meminfo(node: int, sysfs_root: str = "/sys/devices/system/node") -> Dict[str, int]:
    """Byte counts from a NUMA node's meminfo (empty when unreadable)."""
    values = {}
    try:
        with open(os.path.join(sysfs_root, f"node{node}", "meminfo")) as handle:
            for line in handle:
                # "Node 0 MemFree:   123456 kB"
                parts = line.split()
                if len(parts) == 5 and parts[4] == "kB":
                    values[parts[2].rstrip(":")] = int(parts[3]) * 1024
    except (OSError, ValueError):
        return {}
    return values


def node_obtainable_bytes(info: Dict[str, int]) -> Optional[int]:
    """Free plus reclaimable memory of a node, or None when unknown.

    ``FilePages`` counts tmpfs / shared memory and mlocked pages, which reclaim
    cannot free, so ``Shmem`` and ``Unevictable`` are taken out of the page cache.
    """
    if "MemFree" not in info:
        return None
    cache = max(0, info.get("FilePages", 0) - info.get("Shmem", 0) - info.get("Unevictable", 0))
    return info["MemFree"] + cache + info.get("SReclaimable", 0)


# --------------------------------------------------------------------------
# EGM over NVLink (protocol: nvlink)
# --------------------------------------------------------------------------

#: The protocol that runs the store over NVLink with EGM segments.
EGM_PROTOCOL = "nvlink"
EGM_TAG = "STORE_EGM"
#: Most EGM clients one process keeps open (each is a transfer engine and a port).
EGM_MAX_CLIENTS = 16
#: Every EGM segment is a whole number of these, so the size asked for is the
#: size mounted under any HOST_NUMA allocation granularity up to it.
EGM_ALIGN = _GIB
#: A segment counts as not charged to the job when the node lost at least this
#: share of its size more than the job cgroup grew (other ranks' usage can fall
#: meanwhile).
EGM_CHARGED_FRACTION = 0.5
#: Process environment the NVLink transport needs; Mooncake reads it when a
#: client is set up, so it is fixed before the first one.
_EGM_ENV_SET = {
    "MC_MS_AUTO_DISC": "0",
    "MC_USE_TENT": "0",
    "MC_USE_TEV1": "0",
    "MC_ENABLE_PARALLEL_REG_MR": "0",
    "MOONCAKE_STORE_BACKEND": "cpp",
}
_EGM_ENV_POP = (
    "MC_USE_NVLINK_IPC",
    "MC_FORCE_MNNVL",
    "MC_INTRANODE_NVLINK",
    "MC_TE_FILTERS",
    "MC_ENABLE_DEST_DEVICE_AFFINITY",
)
#: Mooncake clients opened in this process over NVLink.
_EGM_STATE = {"clients": 0}
_EGM_STATE_LOCK = threading.Lock()


def egm_segment_bytes(size: int) -> int:
    """The bytes an EGM segment of ``size`` holds: whole `EGM_ALIGN` units, rounded down."""
    return max(0, size) // EGM_ALIGN * EGM_ALIGN


class EgmSetupError(RuntimeError):
    """Mooncake could not set up an EGM client (its ``setup`` returned nonzero)."""


def latch_egm_environment(environ: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Fix the process environment the NVLink transport needs. Idempotent.

    Returns what it changed. Raises when a change is needed after an NVLink
    client was already set up, since that client used the old values.
    """
    environ = os.environ if environ is None else environ
    changed = {
        name: [environ.get(name), value]
        for name, value in _EGM_ENV_SET.items()
        if environ.get(name) != value
    }
    popped = [name for name in _EGM_ENV_POP if name in environ]
    with _EGM_STATE_LOCK:
        if (changed or popped) and _EGM_STATE["clients"] > 0:
            raise RuntimeError(
                f"{EGM_TAG}: the environment changed ({sorted(changed) + popped}) after a "
                "Mooncake client was set up; set it before the first client"
            )
        environ.update(_EGM_ENV_SET)
        for name in popped:
            environ.pop(name, None)
    # A value the deployment set, as opposed to one it left unset, is warned
    # about: it applies to every Mooncake user in the process, such as a
    # cache transceiver on the MOONCAKE backend.
    overridden = sorted(name for name, (was, _) in changed.items() if was is not None) + popped
    if overridden:
        logger.warning(
            f"{EGM_TAG}: protocol {EGM_PROTOCOL!r} overrides {overridden} for every Mooncake "
            f"client in this process: {json.dumps({'set': changed, 'popped': popped})}"
        )
    return {"set": changed, "popped": popped}


#: Stands for a signature with ``*args``, which takes any number of arguments.
_MANY_ARGS = 1 << 30


def _max_positional_args(method: Any) -> Optional[int]:
    """The most positional arguments, ``self`` included, any overload in a docstring takes.

    Returns None when the docstring states no signature.
    """
    name = getattr(method, "__name__", None)
    doc = getattr(method, "__doc__", None) or ""
    counts = []
    for match in re.finditer(rf"\b{re.escape(name or '')}\((.*?)\)\s*->", doc):
        depth, parts, current = 0, [], ""
        for char in match.group(1) + ",":
            depth += char in "[("
            depth -= char in "])"
            if char == "," and depth == 0:
                parts.append(current.strip())
                current = ""
            else:
                current += char
        params = 0
        for part in parts:
            if part.startswith("**") or part == "*":
                break  # Only keyword parameters follow.
            if part.startswith("*"):
                params = _MANY_ARGS  # *args takes any number.
                break
            params += bool(part) and part != "/"
        counts.append(params)
    return max(counts) if counts and name else None


def egm_wheel_check(store_type: Any = None, ssd_tier: bool = False) -> None:
    """Raise unless the Mooncake binding can allocate EGM segments and group loads.

    ``setup`` ignores dictionary keys it does not know, so only its docstring
    tells a wheel with the EGM store pool from one without. With ``ssd_tier``
    the wheel must also take ``ssd_egm_capacity_bytes``, or an owner would
    ignore its SSD reservation. An EGM load passes
    ``batch_get_into_multi_buffers`` a fourth argument that groups its copies
    by segment, which a binding without it rejects only at the first load.
    """
    if store_type is None:
        try:
            from mooncake.store import MooncakeDistributedStore as store_type
        except ImportError as error:
            raise RuntimeError(
                f"{EGM_TAG}: protocol {EGM_PROTOCOL!r} needs the Mooncake Python bindings"
            ) from error
    doc = getattr(getattr(store_type, "setup", None), "__doc__", None) or ""
    keys = ("enable_egm_store_pool", "egm_numa_nodes") + (
        ("ssd_egm_capacity_bytes",) if ssd_tier else ()
    )
    missing = [key for key in keys if key not in doc]
    if missing:
        raise RuntimeError(
            f"{EGM_TAG}: protocol {EGM_PROTOCOL!r}, but this Mooncake wheel cannot allocate EGM "
            f"segments (setup lacks {missing}); there is no RDMA fallback"
        )
    taken = _max_positional_args(getattr(store_type, "batch_get_into_multi_buffers", None))
    if taken is None or taken < 5:
        raise RuntimeError(
            f"{EGM_TAG}: protocol {EGM_PROTOCOL!r}, but this Mooncake wheel has no "
            "batch_get_into_multi_buffers that takes the grouping argument, so every EGM "
            "load would fail; install mooncake-transfer-engine-cuda13 0.3.14 or newer"
        )


def egm_setup_config(
    *,
    hostname: str,
    master: str,
    size: int,
    numa_node: int,
    metadata_server: str = METADATA_SERVER,
) -> Dict[str, str]:
    """The dictionary ``setup`` of a client that provides one EGM segment.

    ``egm_numa_nodes`` names the socket: Mooncake's ``auto`` would follow the
    visible GPUs instead of the share's NUMA node.
    """
    return {
        "local_hostname": hostname,
        "metadata_server": metadata_server,
        "master_server_addr": master,
        "protocol": EGM_PROTOCOL,
        "rdma_devices": "",
        "global_segment_size": str(size),
        "local_buffer_size": "0",
        "enable_egm_store_pool": "true",
        "egm_numa_nodes": str(numa_node),
    }


def _egm_kind(phase: str) -> str:
    return phase if phase in ("startup", "startup_adopted") else "late"


#: Smallest SSD tier an owner gets; below it the owner gets none.
SSD_OWNER_MIN_BYTES = 8 * _GIB
#: Free space the SSD root keeps beyond the room its ledger leaves.
SSD_ROOT_HEADROOM_BYTES = 256 * _GIB
#: The ledger of the SSD tiers reserved under a root, one "<bytes> <dir>" line each.
SSD_LEDGER_NAME = "capacity.lock"
#: Mooncake's variable for the staging buffer an SSD-tier owner allocates beside its segment.
SSD_STAGING_ENV = "MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES"


@dataclass(frozen=True)
class SsdTier:
    """Byte values of ``store_host_donor.ssd_tier``."""

    root: str
    node_capacity: int
    dram_per_node: int


#: Mooncake's staging buffer per SSD owner when SSD_STAGING_ENV is unset
#: (FileStorageConfig::local_buffer_size, 1280 MiB).
SSD_STAGING_DEFAULT_BYTES = 1280 << 20


def ssd_staging_bytes(environ: Optional[Mapping[str, str]] = None) -> int:
    """The staging bytes an SSD-tier owner allocates outside its segment."""
    text = ((os.environ if environ is None else environ).get(SSD_STAGING_ENV) or "").strip()
    # Mooncake's parser takes surrounding whitespace and a leading plus sign.
    digits = text[1:] if text.startswith("+") else text
    return int(digits) if digits.isdigit() else SSD_STAGING_DEFAULT_BYTES


def reserve_ssd_capacity(
    tier: SsdTier, segment_bytes: int
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Reserve the SSD tier of one EGM owner. Returns its setup keys and a record.

    The owner gets the node's SSD capacity in proportion to its DRAM segment,
    cut to the room the node ledger leaves. The setup keys are empty when that
    is less than `SSD_OWNER_MIN_BYTES`. A reservation stays in the ledger for
    the life of the job: the job's node teardown removes the root.
    """
    import fcntl

    requested = tier.node_capacity * segment_bytes // tier.dram_per_node
    with open(os.path.join(tier.root, SSD_LEDGER_NAME), "a+", encoding="ascii") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        ledger.seek(0)
        available = tier.node_capacity - sum(
            int(line.split()[0]) for line in ledger if line.strip()
        )
        free = shutil.disk_usage(tier.root).free
        if free < available + SSD_ROOT_HEADROOM_BYTES:
            raise RuntimeError(
                f"{EGM_TAG}: the SSD root {tier.root} has {free} bytes free, under the "
                f"{available} bytes its ledger leaves plus {SSD_ROOT_HEADROOM_BYTES} bytes headroom"
            )
        capacity = min(requested, available) // _GIB * _GIB
        record = {"requested": requested, "available": available, "capacity": capacity}
        if capacity < SSD_OWNER_MIN_BYTES:
            return {}, record
        path = tempfile.mkdtemp(prefix="owner-", dir=tier.root)
        ledger.write(f"{capacity} {os.path.basename(path)}\n")
        ledger.flush()
    keys = {
        "enable_ssd_offload": "true",
        "ssd_offload_path": path,
        "ssd_egm_capacity_bytes": str(capacity),
    }
    return keys, dict(record, path=path)


# --------------------------------------------------------------------------
# Measured late donation (late_size_per_node: auto with late_measured)
# --------------------------------------------------------------------------

#: The registry of one account's measured donors on a node, in the node lock's
#: directory. The directory is shared with other accounts and sticky, so a file
#: of another account could be neither read nor replaced: each account has its own.
REGISTRY_NAME = "measured-registry-{uid}.json"
#: Pause between retries of a fixed donor's uncharged-segment publication.
FIXED_PUBLISH_RETRY_S = 30.0
#: Seconds between checks for a context server's first request.
TRAFFIC_POLL_S = 5.0


def _pending_stop_path(registry: "NodeRegistry") -> str:
    """The file beside ``registry`` whose shared lock a fixed or AUTO EGM donor of
    the job holds from a setup until the segment proves charged or its uncharged
    stop is in the registry."""
    return f"{registry.path}.{hashlib.sha256(registry.job.encode()).hexdigest()[:16]}.pending"


def _stop_pending(registry: "NodeRegistry") -> bool:
    """Whether a donor holds the job's pending-stop file (node lock held); an
    unreadable one counts as held, an unheld one is removed."""
    import fcntl

    path = _pending_stop_path(registry)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with contextlib.suppress(OSError):
            os.unlink(path)
    except OSError:
        return True
    finally:
        os.close(fd)
    return False


@dataclass(frozen=True)
class MeasuredAuto:
    """Parameters of the measured late donation, in bytes and seconds."""

    #: Kept free per GPU in use; never lent.
    buffer_per_gpu: int = 36 * _GIB
    #: The same on the head node (frontend, client and pool master).
    head_buffer_per_gpu: int = 64 * _GIB
    #: Most that all measured donors of this job on a node lend together.
    max_lent_per_node: Optional[int] = None
    #: Optional cap on the per-GPU budget.
    budget_per_gpu: Optional[int] = None
    head_hosts: Optional[Sequence[str]] = None
    #: Seconds between lending passes.
    topup_seconds: float = 300.0
    #: Seconds between usage samples for the growth slope.
    sample_seconds: float = 30.0
    #: The slope is fit over the samples of this many last seconds.
    slope_window_seconds: float = 900.0
    #: A slope needs samples that span at least this many seconds.
    min_slope_span_seconds: float = 240.0
    #: Seconds left when the job's end time is unknown.
    horizon_seconds: float = 7200.0
    #: A pass lends nothing smaller than this.
    min_segment: int = 2 * _GIB
    #: Each NUMA node's segment is a multiple of this.
    granularity: int = _GIB
    #: A context server lends anyway when no request arrived within this many seconds.
    traffic_timeout_seconds: float = 1800.0
    #: The first lend also waits for a growth slope.
    first_lend_needs_slope: bool = True
    #: Quick passes after a lend that failed or came in short.
    lend_retries: int = 3
    #: Delay of the first such pass; each further one doubles it.
    lend_retry_seconds: float = 30.0
    #: Quick passes after a growth-guard hold while this donor lent nothing.
    guard_resamples: int = 3
    #: Delay of each such pass.
    guard_resample_seconds: float = 30.0


def _read_meminfo(path: str) -> Dict[str, int]:
    values = {}
    try:
        with open(path) as handle:
            for line in handle:
                # "MemTotal:       1051992596 kB"
                parts = line.split()
                if len(parts) == 3 and parts[2] == "kB":
                    values[parts[0].rstrip(":")] = int(parts[1]) * 1024
    except (OSError, ValueError):
        return {}
    return values


def node_used_nonfile(path: str = "/proc/meminfo") -> Optional[int]:
    """Node memory in use that reclaim cannot free, or None when unreadable.

    It is the total less free memory and the page cache and buffers reclaim can
    free: the file LRUs, which hold neither shared memory nor mlocked pages, so
    locked anonymous memory is not counted twice. Without them, ``Cached`` less
    ``Shmem`` and ``Unevictable``, as in `node_obtainable_bytes`.
    """
    info = _read_meminfo(path)
    if not all(k in info for k in ("MemTotal", "MemFree", "Cached", "Shmem")):
        return None
    if "Active(file)" in info and "Inactive(file)" in info:
        cache = info["Active(file)"] + info["Inactive(file)"]
    else:
        cache = info.get("Buffers", 0) + max(
            0, info["Cached"] - info["Shmem"] - info.get("Unevictable", 0)
        )
    return max(0, info["MemTotal"] - info["MemFree"] - cache)


def node_gpu_count(
    proc_dir: str = "/proc/driver/nvidia/gpus", dev_dir: str = "/dev"
) -> Optional[int]:
    """GPUs on the node, whatever CUDA_VISIBLE_DEVICES is; None when unknown."""
    for directory, wanted in ((proc_dir, r"[^.].*"), (dev_dir, r"nvidia\d+")):
        try:
            count = len([name for name in os.listdir(directory) if re.fullmatch(wanted, name)])
        except OSError:
            count = 0
        if count:
            return count
    return None


def growth_slope(
    samples: Sequence[Tuple[float, int]], now: float, window: float, min_span: float
) -> Optional[float]:
    """Least-squares slope, in bytes per second, of the ``(time, bytes)`` samples
    of the last ``window`` seconds; None when they span less than ``min_span``."""
    recent = [(t, v) for t, v in samples if now - window <= t <= now]
    if len(recent) < 2 or recent[-1][0] - recent[0][0] < min_span:
        return None
    count = len(recent)
    mean_t = sum(t for t, _ in recent) / count
    mean_v = sum(v for _, v in recent) / count
    var = sum((t - mean_t) ** 2 for t, _ in recent)
    if var <= 0:
        return None
    return sum((t - mean_t) * (v - mean_v) for t, v in recent) / var


def _scontrol_end_time(job_id: str) -> Optional[float]:
    executable = shutil.which("scontrol")
    if executable is None:
        return None
    try:
        out = subprocess.run(  # nosec B603 - fixed argv, no shell
            [executable, "show", "job", "-o", job_id],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"\bEndTime=(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", out)
    if match is None:
        return None
    return time.mktime(time.strptime(match.group(1), "%Y-%m-%dT%H:%M:%S"))


def job_end_epoch(
    environ: Mapping[str, str], scontrol: Callable[[str], Optional[float]] = _scontrol_end_time
) -> Tuple[Optional[float], str]:
    """(epoch at which the job ends, source), or (None, "unknown")."""
    text = environ.get("SLURM_JOB_END_TIME")
    if text and text.strip().isdigit():
        return float(text.strip()), "SLURM_JOB_END_TIME"
    job = environ.get("SLURM_JOB_ID")
    if job and job.strip().isdigit():
        end = scontrol(job.strip())
        if end is not None:
            return end, "scontrol"
    return None, "unknown"


def measured_lend(
    *,
    node_budget: int,
    node_buffer: int,
    usage: int,
    lent_node: int,
    lent_unit: int,
    weight: float,
    active_gpus: float,
    max_lent_per_node: Optional[int],
    slope: Optional[float],
    seconds_left: float,
    require_slope: bool,
    granularity: int,
    min_segment: int,
) -> Tuple[int, str, Dict[str, Any]]:
    """Bytes one donor may lend now, the reason, and the terms.

    The node can take ``budget - buffer - usage``; the donor its GPU share of
    the node's lendable memory (usage without measured lends) less what it
    lent. ``max_lent_per_node`` caps that share and the node's outstanding
    total, also for a late donor. Nothing is lent while the growth slope,
    carried to the job's end, would use up the buffer.
    """
    base_usage = usage - lent_node
    node_room = node_budget - node_buffer - usage
    share = weight / active_gpus if active_gpus > 0 else 0.0
    unit_room = int((node_budget - node_buffer - base_usage) * share) - lent_unit
    rooms = [node_room, unit_room]
    cap_room = None
    if max_lent_per_node is not None:
        cap_room = min(int(max_lent_per_node * share) - lent_unit, max_lent_per_node - lent_node)
        rooms.append(cap_room)
    growth = None if slope is None else max(0.0, slope) * max(0.0, seconds_left)
    terms = {
        "node_room": node_room,
        "unit_room": unit_room,
        "cap_room": cap_room,
        "projected_growth": None if growth is None else int(growth),
        "usage_without_auto": base_usage,
    }
    amount = max(0, min(rooms)) // granularity * granularity
    if node_room < 0 and lent_node > 0:
        # What is lent leaves less than the buffer (usage grew, or a donor
        # registered and raised it): lend nothing until the room is back.
        return 0, "buffer_short", terms
    if slope is None and require_slope:
        return 0, "slope_unknown", terms
    if growth is not None and growth > 0 and growth >= node_buffer:
        return 0, "growth_guard", terms
    if cap_room is not None and cap_room <= 0:
        return 0, "max_lent", terms
    if amount < max(min_segment, granularity):
        return 0, "no_room", terms
    return amount, "room", terms


def cgroup_identity(path: Optional[str]) -> Optional[str]:
    """The device and inode of the cgroup directory ``path``, or None.

    Each container sees its own cgroup as ``/sys/fs/cgroup``, so only this
    identity compares cgroups across containers.
    """
    if not path:
        return None
    try:
        status = os.stat(path)
    except OSError:
        return None
    return f"{status.st_dev}:{status.st_ino}"


class NodeRegistry:
    """The GPUs and measured lends of the donors on this node, in one JSON file.

    Written under the node lock and replaced atomically (reads take no lock).
    `units` returns this job's live entries. A write keeps other jobs' entries
    and drops those of gone processes in this PID namespace and those not
    rewritten for `STALE_SECONDS` past ``quiet_s`` (the owner's longest quiet),
    unless their process still holds its liveness file's lock (``live``).
    """

    #: This process's liveness files and their descriptors, locked until it exits.
    _held: Dict[str, int] = {}
    #: Held while a descriptor is opened and recorded, and across a fork.
    _held_lock = threading.Lock()

    #: An entry not rewritten for this long past its ``quiet_s`` belongs to a job that is gone.
    STALE_SECONDS = 24 * 3600.0

    def __init__(self, path: str, job: str) -> None:
        self.path = path
        self.job = job

    @staticmethod
    def _pid_namespace() -> str:
        try:
            return os.readlink("/proc/self/ns/pid")
        except OSError:
            return ""

    @staticmethod
    def _start_time(pid: int) -> Optional[str]:
        """The process's start time (``/proc/<pid>/stat`` field 22), which tells a
        reused PID apart; None when unreadable."""
        try:
            with open(f"/proc/{pid}/stat", "rb") as handle:
                return handle.read().rsplit(b")", 1)[1].split()[19].decode()
        except (OSError, IndexError, UnicodeDecodeError):
            return None

    def _all_live(self) -> Dict[str, Dict[str, Any]]:
        """Every job's entries, without those that are provably gone.

        Raises:
            OSError, ValueError: The file exists but cannot be read. Nothing is
                written then, so a transient failure never erases other loans.
        """
        try:
            with open(self.path) as handle:
                data = json.load(handle)
        except FileNotFoundError:
            data = {"units": {}}
        units = data.get("units") if isinstance(data, dict) else None
        if not isinstance(units, dict):
            raise ValueError(f"{LOG_TAG}: the node registry {self.path} is not readable")
        namespace = self._pid_namespace()
        now = time.time()
        live = {}
        for key, unit in units.items():
            if not isinstance(unit, dict):
                continue
            if namespace and unit.get("ns") == namespace and isinstance(unit.get("pid"), int):
                # A process this namespace can see: alive or gone, whatever its age.
                try:
                    os.kill(unit["pid"], 0)
                except ProcessLookupError:
                    self._owner_alive(unit.get("live"))  # removes the file
                    continue
                except PermissionError:
                    pass
                start = self._start_time(unit["pid"])
                if unit.get("start") is not None and start is not None and start != unit["start"]:
                    self._owner_alive(unit.get("live"))  # the PID was reused: gone
                    continue
            else:
                # A process this namespace cannot see, of any job (a killed
                # container leaves its entry): kept while its owner refreshes it.
                stamp = unit.get("ts")
                quiet = unit.get("quiet_s", 0)
                if not isinstance(quiet, (int, float)) or quiet < 0:
                    quiet = 0
                if (
                    not isinstance(stamp, (int, float)) or now - stamp > self.STALE_SECONDS + quiet
                ) and not self._owner_alive(unit.get("live")):
                    continue
            live[key] = unit
        return live

    def units(self) -> Dict[str, Dict[str, Any]]:
        return {
            key: unit for key, unit in self._all_live().items() if str(unit.get("job")) == self.job
        }

    def put(self, key: str, unit: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        everyone = self._all_live()
        new = self._live_path(self._live_name(key)) not in self._held
        everyone[key] = {
            **unit,
            "job": self.job,
            "pid": os.getpid(),
            "ns": self._pid_namespace(),
            "start": self._start_time(os.getpid()),
            "ts": time.time(),
            "live": self._hold_live(key),
        }
        try:
            self._write(everyone)
        except BaseException:
            if new:  # no entry names it: release it
                self._release(key)
            raise
        return {k: u for k, u in everyone.items() if str(u.get("job")) == self.job}

    def remove(self, key: str) -> None:
        try:
            everyone = self._all_live()
            if everyone.pop(key, None) is not None:
                self._write(everyone)
        finally:  # an entry left behind then expires like an abandoned one
            self._release(key)

    def _release(self, key: str) -> None:
        path = self._live_path(self._live_name(key))
        with self._held_lock:
            fd = self._held.pop(path, None)
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.unlink(path)
                os.close(fd)

    @staticmethod
    def _live_name(key: str) -> str:
        return ".live-" + hashlib.sha256(key.encode()).hexdigest()[:32]

    def _live_path(self, name: str) -> str:
        return os.path.join(os.path.dirname(self.path) or ".", name)

    def _hold_live(self, key: str) -> str:
        """Lock a liveness file for ``key`` until this process exits; returns its name.

        A reader in another PID namespace cannot test the PID, but can test the lock.
        """
        import fcntl

        path = self._live_path(self._live_name(key))
        with self._held_lock:
            if path not in self._held:
                created = True
                try:
                    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
                except FileExistsError:  # e.g. a forked child's: never removed here
                    fd, created = os.open(path, os.O_RDWR | os.O_NOFOLLOW), False
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    os.close(fd)
                    if created:
                        with contextlib.suppress(OSError):
                            os.unlink(path)
                    raise
                self._held[path] = fd
        return os.path.basename(path)

    def _owner_alive(self, name: Any) -> bool:
        """Whether the owner of the liveness file ``name`` still holds its lock.
        A file whose owner is gone is removed."""
        import fcntl

        if not isinstance(name, str) or not re.fullmatch(r"\.live-[0-9a-f]{32}", name):
            return False
        try:
            fd = os.open(self._live_path(name), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return False
        except OSError:
            return True  # unknown: an entry that may hold a stop is kept
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            return True  # held (EWOULDBLOCK), or unknown
        else:
            with contextlib.suppress(OSError):
                os.unlink(self._live_path(name))
            return False
        finally:
            os.close(fd)

    @staticmethod
    def _after_fork_in_child() -> None:
        # A forked child's copies would keep the parent's locks after it exits.
        for fd in NodeRegistry._held.values():
            with contextlib.suppress(OSError):
                os.close(fd)
        NodeRegistry._held.clear()
        NodeRegistry._held_lock.release()

    def _write(self, units: Dict[str, Dict[str, Any]]) -> None:
        handle = tempfile.NamedTemporaryFile(
            "w", dir=os.path.dirname(self.path) or ".", prefix=".registry-", delete=False
        )
        try:
            with handle:
                json.dump({"units": units}, handle, sort_keys=True)
            os.replace(handle.name, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(handle.name)
            raise


os.register_at_fork(
    before=NodeRegistry._held_lock.acquire,
    after_in_parent=NodeRegistry._held_lock.release,
    after_in_child=NodeRegistry._after_fork_in_child,
)


@dataclass
class MeasuredProbes:
    """Where the measured mode reads the node from; tests inject files.

    ``registry_path`` "" puts the registry in the node lock's directory.
    """

    meminfo_path: str = "/proc/meminfo"
    gpu_proc_dir: str = "/proc/driver/nvidia/gpus"
    dev_dir: str = "/dev"
    registry_path: Optional[str] = ""
    environ: Optional[Mapping[str, str]] = None
    clock: Callable[[], float] = time.time
    scontrol: Callable[[str], Optional[float]] = _scontrol_end_time


# --------------------------------------------------------------------------
# The donor
# --------------------------------------------------------------------------


@dataclass
class _Registration:
    phase: str
    share: DonorShare
    bytes: int
    store: Any = None
    segment_ids: List[str] = field(default_factory=list)
    segment_name: str = ""
    own_client: bool = True
    #: The address the segment registers under; None takes the donor's.
    hostname: Optional[str] = None


def node_lock_path(environ: Optional[Mapping[str, str]] = None) -> Tuple[str, bool]:
    """The node lock's path, and whether the deployment named its directory."""
    environ = os.environ if environ is None else environ
    directory = environ.get(NODE_LOCK_DIR_ENV)
    if directory:
        return os.path.join(directory, NODE_LOCK_NAME), True
    return NODE_LOCK_PATH, False


def require_shared_node_lock(budget: str, environ: Optional[Mapping[str, str]] = None) -> None:
    """Refuse a donor that checks host-wide memory against an unshared lock.

    Containers on one host see the same host memory but can each have a
    private /dev/shm, so the default lock only serializes the donors of one
    container. A donor checking host-wide room needs the lock every donor on
    the host takes, in a directory the deployment names.
    """
    if not node_lock_path(environ)[1]:
        raise RuntimeError(
            f"{LOG_TAG}: {budget} counts memory every container on this host shares, "
            f"so donors in other containers must take the same node lock. Set "
            f"{NODE_LOCK_DIR_ENV} to a directory that every donor on the host opens "
            "(for example a host /dev/shm or /tmp mount shared by its containers)"
        )


def _shared_lock_file(path: str, create: bool) -> int:
    """Open ``path`` for locking, in a directory no other account can swap it in.

    ``create`` makes a missing directory as a sticky, world-writable one, so
    every account on the node opens the same file.
    """
    directory = os.path.dirname(path)
    if create and not os.path.lexists(directory):
        _create_shared_directory(directory)
    info = os.lstat(directory)
    if not stat.S_ISDIR(info.st_mode):
        raise OSError(f"{directory} is not a directory")
    if info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX:
        raise OSError(
            f"{directory} is writable by other users without the sticky bit "
            f"(mode {info.st_mode & 0o7777:o}), so the lock file could be replaced"
        )
    fd = _open_lock_file(path)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"{path} is not a regular file")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _create_shared_directory(directory: str) -> None:
    """Create ``directory`` sticky and world-writable, like /tmp.

    It appears under its name only with that mode, so another account never
    finds it closed to it (and falls back to a private lock) mid-creation.
    """
    staged = f"{directory}.{os.getpid()}.{threading.get_ident()}"
    os.mkdir(staged, 0o700)
    try:
        # Anyone may create the lock; nobody may remove another's.
        os.chmod(staged, 0o1777)  # nosec B103 - sticky shared lock directory
        os.rename(staged, directory)
    except OSError:
        # Another donor created it first: use theirs.
        with contextlib.suppress(OSError):
            os.rmdir(staged)
        if not os.path.isdir(directory):
            raise


def _open_lock_file(path: str) -> int:
    """Open the lock file, creating it so that every account can open it.

    The file appears under its name only once it is open to everyone (a
    umask-restricted file would lock other accounts out).
    """
    flags = os.O_NOFOLLOW | os.O_CLOEXEC
    for _ in range(2):
        try:
            return os.open(path, os.O_RDWR | flags)
        except PermissionError:
            # Another account's file: flock needs no write access.
            return os.open(path, os.O_RDONLY | flags)
        except FileNotFoundError:
            pass
        staged = f"{path}.{os.getpid()}.{threading.get_ident()}"
        fd = os.open(staged, os.O_RDWR | os.O_CREAT | os.O_EXCL | flags, 0o600)
        try:
            os.fchmod(fd, 0o666)  # nosec B103 - every account must open the lock
            os.link(staged, path)
        except FileExistsError:
            os.close(fd)  # another donor created it first: open theirs
            continue
        except BaseException:
            os.close(fd)
            raise
        finally:
            with contextlib.suppress(OSError):
                os.unlink(staged)
        return fd
    raise OSError(f"{path} keeps disappearing while it is opened")


def _acquire(fd: int, path: str, stop: threading.Event) -> None:
    """Take the lock, giving up once one holder keeps it past JOIN_TIMEOUT_S."""
    import fcntl

    holder, since, logged = None, time.monotonic(), time.monotonic()
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            pass
        # Each hold writes a record of itself, so the timer restarts for
        # every new holder and a queue of owners is not cut short.
        try:
            current = os.pread(fd, 128, 0).decode(errors="replace").strip()
        except OSError:
            current = holder
        now = time.monotonic()
        if current != holder:
            holder, since = current, now
        if now - since > JOIN_TIMEOUT_S:
            raise RuntimeError(
                f"{LOG_TAG}: the node-local lock {path} has been held by "
                f"{holder or 'an unknown holder'} for over {JOIN_TIMEOUT_S:.0f} s; "
                "refusing to wait longer"
            )
        if now - logged >= _LOCK_LOG_S:
            logged = now
            logger.warning(f"{LOG_TAG}: waiting for the node-local lock {path} ({holder})")
        if stop.wait(_LOCK_POLL_S):
            raise _Stopped()
    with contextlib.suppress(OSError):  # the record is informational
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"pid {os.getpid()} at {time.time():.3f}".encode(), 0)


@contextlib.contextmanager
def node_lock(
    lock_path: Optional[str] = "", stop: Optional[threading.Event] = None
) -> Iterator[None]:
    """Hold the node-local lock; refuse to allocate when no lock can be taken.

    Every donor on a node, in a server or standalone, takes it around its room
    check and its allocation, so two of them never both count the same room.
    ``""`` means `node_lock_path` and ``None`` no lock at all. Nothing falls
    back to another path: a lock other donors do not open would not serialize
    them, so an unusable lock refuses the allocation instead.
    """
    create = False
    if lock_path == "":
        lock_path, named = node_lock_path()
        # Only the default directory is created; a named one must exist.
        create = not named
    fd = None
    if lock_path:
        try:
            fd = _shared_lock_file(lock_path, create=create)
        except OSError as error:
            raise RuntimeError(
                f"{LOG_TAG}: cannot take the node-local lock {lock_path} ({error}); refusing "
                "to allocate without serializing this node's owners"
            ) from error
    try:
        if fd is not None:
            _acquire(fd, lock_path, stop if stop is not None else threading.Event())
        yield
    finally:
        if fd is not None:
            os.close(fd)  # closing releases the flock


def _default_store_factory() -> Any:
    try:
        from mooncake.store import MooncakeDistributedStore
    except ImportError as error:
        raise ImportError(
            "store_host_donor needs the Mooncake Python bindings (mooncake-transfer-engine-cuda13)"
        ) from error
    return MooncakeDistributedStore()


def _store_type(factory: Callable[[], Any]) -> Optional[type]:
    """The store class ``factory`` makes, or None for the installed binding's.

    A class or a ``functools.partial`` of one names its class. Any other
    callable (a function or a lambda) names none, so one store is made to read
    its type; that store is not set up.
    """
    if factory is _default_store_factory:
        return None
    target = factory.func if isinstance(factory, functools.partial) else factory
    if isinstance(target, type):
        return target
    return type(factory())


def _parse(value: Any) -> int:
    from .connectors.mooncake_store.config import parse_size

    return parse_size(value, strict_units=True)


class StoreHostDonor:
    """This process's lent host memory. One per process; see `active_donor`."""

    def __init__(
        self,
        *,
        master: str,
        shares: Sequence[DonorShare],
        rank: int,
        local_rank: int,
        local_size: int,
        protocol: str = "rdma",
        metadata_server: str = METADATA_SERVER,
        device_name: str = "",
        local_buffer_size: int = _GIB,
        local_hostname: Optional[str] = None,
        late_mode: str = "auto",
        late_delay_seconds: float = 0.0,
        late_auto: Optional[LateAuto] = None,
        measured: Optional[MeasuredAuto] = None,
        probes: Optional[MeasuredProbes] = None,
        startup_per_node: int = 0,
        numa_nodes: Sequence[int] = (),
        head_role: Callable[..., tuple] = head_node_role,
        job_memory: Optional[Callable[[], Dict[str, Any]]] = None,
        node_lock: Any = _DEFAULT_LOCK,
        store_factory: Callable[[], Any] = _default_store_factory,
        bind_thread: Callable[[int], None] = _bind_current_thread,
        meminfo: Callable[[int], Dict[str, int]] = node_meminfo,
        egm: bool = False,
        hbm_lend: Optional[StoreHbmLend] = None,
        ssd_tier: Optional[SsdTier] = None,
    ) -> None:
        if late_mode not in ("auto", "same_client", "new_client"):
            raise ValueError(f"{LOG_TAG}: unknown late_mode {late_mode!r}")
        self.egm = bool(egm)
        egm_overrides: Dict[str, Any] = {}
        if self.egm:
            # Each EGM segment is its own client: a segment mounted on an
            # existing client is plain host memory peers cannot reach over
            # NVLink, and a provider needs no transfer buffer.
            egm_overrides = {
                "device_name": device_name,
                "local_buffer_size": local_buffer_size,
                "late_mode": late_mode,
            }
            device_name, local_buffer_size, late_mode = "", 0, "new_client"
        if not 0 <= late_delay_seconds <= threading.TIMEOUT_MAX:
            raise ValueError(
                f"{LOG_TAG}: late_delay_seconds must be between 0 and {threading.TIMEOUT_MAX}"
            )
        self.master = master
        self.shares = list(shares)
        self.rank = rank
        self.local_rank = local_rank
        self.local_size = local_size
        if protocol != "rdma" and not self.egm:
            raise ValueError(
                f"{LOG_TAG}: a donation needs an rdma pool, not {protocol!r}: a tcp segment is "
                "committed only when the pool writes it, so no room check can hold"
            )
        self.protocol = EGM_PROTOCOL if self.egm else protocol
        self.metadata_server = metadata_server
        self.device_name = device_name
        self.local_buffer_size = local_buffer_size
        self.local_hostname = local_hostname
        self.late_mode = late_mode
        self.late_delay_seconds = float(late_delay_seconds)
        self.late_auto = late_auto
        self.startup_per_node = startup_per_node
        self.numa_nodes = list(numa_nodes)
        if late_auto is not None and not self.numa_nodes:
            raise ValueError(f"{LOG_TAG}: late_auto needs the NUMA node list")
        if measured is not None and (late_auto is not None or not self.numa_nodes):
            raise ValueError(
                f"{LOG_TAG}: measured sizing needs the NUMA node list and excludes late_auto"
            )
        self._head_role = head_role
        self._job_memory = job_memory if job_memory is not None else _default_job_memory
        self._node_lock_path = "" if node_lock is _DEFAULT_LOCK else node_lock
        self.measured = measured
        self._measured_lending = False  # set while a measured pass allocates
        self._probes = replace(probes) if probes is not None else MeasuredProbes()
        if self._probes.registry_path == "":
            lock = node_lock_path()[0] if self._node_lock_path == "" else self._node_lock_path
            self._probes.registry_path = (
                os.path.join(os.path.dirname(lock), REGISTRY_NAME.format(uid=os.getuid()))
                if lock
                else None
            )
        #: Set by the executor: True once the server received its first request.
        self.traffic_probe: Optional[Callable[[], bool]] = None
        #: Set by the executor: wait for the first request before the first lend.
        self.wait_traffic = False
        self._unit_key = f"{socket.gethostname()}:{os.getpid()}:{rank}:{uuid.uuid4().hex[:12]}"
        self._auto_lent = 0
        self._auto_passes = 0
        self._auto_samples: deque = deque()
        self._auto_sample_scope: Optional[tuple] = None
        self._auto_short_logged = False
        #: A fixed donor's uncharged segment the registry did not take yet.
        self._fixed_unpublished: Optional[tuple] = None
        #: The pending-stop file this donor holds (see `_hold_pending_stop`), or None.
        self._pending_path: Optional[str] = None
        self._auto_retries = 0
        self._auto_resamples = 0
        self._auto_head: Optional[tuple] = None
        self._auto_job_end: Optional[tuple] = None
        self._auto_started = False
        self._held_since: Optional[float] = None
        self.late_auto_record: Optional[Dict[str, Any]] = None
        self._late_auto_role: Optional[tuple] = None
        self._store_factory = store_factory
        self._bind_thread = bind_thread
        self._meminfo = meminfo
        self._lock = threading.Lock()
        self._registrations: List[_Registration] = []
        self._startup_thread: Optional[threading.Thread] = None
        self._startup_error: Optional[BaseException] = None
        self._late_thread: Optional[threading.Thread] = None
        self._late_error: Optional[BaseException] = None
        self._late_done = False
        #: Whether an EGM late pass has started; it runs at most once.
        self._egm_late_claimed = False
        self._closed = False
        # Set once an owner asks to retire this donor; a later start may then
        # retry a release that failed (see `_reserve_active_slot`).
        self.retire_requested = False
        self._close_lock = threading.Lock()
        self._stop = threading.Event()
        #: Why EGM lending stopped for good, or None.
        self._egm_stop: Optional[str] = None
        self._egm_held_stop = False  # whether memory this donor keeps until exit caused it
        #: This rank's offer for the name its node's ranks share a
        #: lending permit under (see `set_egm_scope`).
        self.egm_scope_token = uuid.uuid4().hex
        #: The name this server's ranks on the node agreed on, or None.
        self._egm_scope: Optional[str] = None
        #: Whether `set_egm_scope` already tried to issue the lending permit.
        self._permit_issued = False
        #: Whether it failed, so this rank lends no AUTO share.
        self._permit_failed = False
        #: GPU memory this rank lends next to the host shares, or None.
        self.hbm_lend = hbm_lend
        if ssd_tier is not None and not self.egm:
            raise ValueError(f"{LOG_TAG}: an SSD tier needs protocol {EGM_PROTOCOL!r} (EGM)")
        #: The SSD tier every EGM owner of this rank gets, or None.
        self.ssd_tier = ssd_tier
        if self.egm:
            # The latch sets MOONCAKE_STORE_BACKEND, which mooncake.store
            # reads when the wheel check first imports it.
            env = latch_egm_environment()
            egm_wheel_check(_store_type(store_factory), ssd_tier=ssd_tier is not None)
            record = {
                "rank": rank,
                "local_rank": local_rank,
                "numa": self.numa_nodes,
                "owned": [s.numa_node for s in self.shares],
                "env": env,
                "ignored": egm_overrides,
            }
            logger.info(f"{EGM_TAG}_ENGAGED {json.dumps(record, sort_keys=True)}")

    # -- helpers ----------------------------------------------------------

    def _hostname(self) -> str:
        if self.local_hostname:
            return self.local_hostname
        from .connectors.mooncake_store.config import local_address

        return local_address(self.master)

    @contextlib.contextmanager
    def _node_serialized(self) -> Iterator[None]:
        """Hold the node-local lock (see `node_lock`) and time how long it is held."""
        with node_lock(self._node_lock_path, self._stop):
            self._held_since = time.monotonic()
            try:
                yield
            finally:
                self._held_since = None

    def _check_headroom(
        self,
        node: int,
        size: int,
        client: bool = False,
        auto: bool = False,
        spare: int = 0,
    ) -> Dict[str, int]:
        """Refuse an allocation the NUMA node or the job cgroup cannot take.

        An ``auto`` allocation (an AUTO late share, or the client opened only
        for one) must also keep, re-read now, what its fit kept: the per-GPU
        margin of this server's ranks on the socket, and the process reserve
        under the job bound (``late_auto.job_memory_limit`` against the host
        memory in use). ``spare`` is room it must leave on both on top.

        The registering thread is bound to ``node`` (``MPOL_BIND``), which keeps
        a segment mounted at ``cpu:<node>`` there. It also keeps a new client's
        segment and transfer buffer there: Mooncake 0.3.14's ``setup`` passes
        the NIC NUMA nodes through ``FilterNumaNodesToAllowed``, which drops
        every node outside the thread's ``MPOL_BIND`` set. Returns ``node``'s
        meminfo.
        """
        # Mooncake rounds a segment up to whole slabs, and opening a client
        # also allocates its transfer buffer under the binding.
        need = slab_rounded(size) + (self.local_buffer_size if client else 0)
        node_need = need
        kept = NODE_HEADROOM_BYTES + (self._socket_margin() + spare if auto else 0)
        info = self._meminfo(node)
        obtainable = node_obtainable_bytes(info)
        if self._measured_lending and obtainable is None:  # a node budget is no socket room
            raise _NoRoom(
                f"{LOG_TAG}: NUMA node {node} memory is unreadable; holding a measured lend"
            )
        if auto and obtainable is None:
            # An optional AUTO allocation needs the socket's room established.
            raise _NoRoom(
                f"{LOG_TAG}: NUMA node {node} memory is unreadable; deferring an optional "
                "AUTO allocation that could not keep its socket headroom"
            )
        if obtainable is not None and obtainable < node_need + kept:
            raise _NoRoom(
                f"{LOG_TAG}: NUMA node {node} has {obtainable / _GIB:.1f} GiB free or "
                f"reclaimable, short of {node_need / _GIB:.1f} GiB (share and transfer buffer) "
                f"plus {kept / _GIB:.1f} GiB kept free; refusing an "
                "allocation that would invoke the OOM killer"
            )
        # The pinned pages also count against the job's memory cgroup, which
        # can be far smaller than the node: refuse what cannot fit under it.
        job = self._job_memory()
        limit, nonfile = job.get("limit"), job.get("nonfile")
        if limit is not None and (nonfile is None or need > limit - nonfile):
            held = "unknown" if nonfile is None else f"{nonfile / _GIB:.1f} GiB"
            raise _NoRoom(
                f"{LOG_TAG}: {need / _GIB:.1f} GiB does not fit the memory cgroup "
                f"{job.get('path')} ({limit / _GIB:.1f} GiB limit, {held} held); refusing an "
                "allocation that could be OOM-killed"
            )
        if auto:
            bound = _job_bound(job, self.late_auto.job_memory_limit)
            reserve = self._late_process_reserve() + spare
            # An EGM AUTO segment, like AUTO sizing, needs a readable bound.
            unbounded = self.egm and not bound.limited
            if unbounded or (bound.limited and (bound.room is None or need + reserve > bound.room)):
                room = (
                    f"unreadable {bound.unreadable}"
                    if bound.room is None
                    else f"{bound.room / _GIB:.1f} GiB of room"
                )
                raise _NoRoom(
                    f"{LOG_TAG}: {need / _GIB:.1f} GiB plus {reserve / _GIB:.1f} GiB kept for "
                    f"this server's processes does not fit the job memory bound ({room}); "
                    "refusing an allocation over the configured job limit"
                )
        return info

    def _egm_room(self, node: int, auto: bool) -> Optional[int]:
        """The largest EGM segment that `_check_headroom` accepts on ``node`` now.

        It counts the new client's transfer buffer the same way the check
        does. An ``auto`` segment also keeps the socket margin and the process
        reserve under the job bound. Returns None when the node's memory is
        unreadable.
        """
        obtainable = node_obtainable_bytes(self._meminfo(node))
        if obtainable is None:
            return 0 if auto else None
        room = obtainable - NODE_HEADROOM_BYTES
        job = self._job_memory()
        limit, nonfile = job.get("limit"), job.get("nonfile")
        if limit is not None and nonfile is not None:
            room = min(room, limit - nonfile)
        if auto:
            room -= self._socket_margin()
            bound = _job_bound(job, self.late_auto.job_memory_limit)
            if not bound.limited or bound.room is None:
                # AUTO sizing lends nothing without a readable job bound.
                return 0
            room = min(room, bound.room - self._late_process_reserve())
        # An SSD-tier owner also allocates its staging buffer beside the segment.
        staging = ssd_staging_bytes() if self.ssd_tier is not None else 0
        return max(0, room - self.local_buffer_size - staging)

    def _late_process_reserve(self) -> int:
        """Host memory an AUTO late share leaves for this server's processes."""
        auto = self.late_auto
        head, _ = self._late_auto_head()
        peak = auto.head_process_peak_per_gpu if head else auto.process_peak_per_gpu
        return self.local_size * (peak + auto.margin_per_gpu)

    def _socket_margin(self) -> int:
        """Per-GPU margin of this server's ranks on one socket, kept free there."""
        ranks_per_socket = -(-self.local_size // max(1, len(self.numa_nodes)))
        return ranks_per_socket * self.late_auto.margin_per_gpu

    def _log_registered(
        self,
        reg: _Registration,
        seconds: float,
        before: Dict[str, int],
        egm: Optional[Dict[str, Any]] = None,
    ) -> None:
        after = self._meminfo(reg.share.numa_node)
        drop = (
            (before.get("MemFree", 0) - after.get("MemFree", 0)) / _GIB
            if before and after
            else None
        )
        # MemFree alone under-reads when the kernel reclaims page cache to back the
        # bound pages; free plus reclaimable memory falls by what was allocated.
        was, now = node_obtainable_bytes(before), node_obtainable_bytes(after)
        taken = (was - now) / _GIB if was is not None and now is not None else None
        record = {
            "phase": reg.phase,
            "rank": self.rank,
            "local_rank": self.local_rank,
            "numa_node": reg.share.numa_node,
            "bytes": reg.bytes,
            "gib": round(reg.bytes / _GIB, 3),
            "segment": reg.segment_name,
            "segment_ids": reg.segment_ids,
            "client": "new" if reg.own_client else "same",
            "master": self.master,
            "protocol": self.protocol,
            "seconds": round(seconds, 2),
            "node_memfree_drop_gib": None if drop is None else round(drop, 2),
            "node_obtainable_drop_gib": None if taken is None else round(taken, 2),
            "host": socket.gethostname(),
            "pid": os.getpid(),
        }
        if egm is not None:
            record.update(memory="egm", kind=_egm_kind(reg.phase), **egm)
        logger.info(f"{LOG_TAG}_REGISTERED {json.dumps(record, sort_keys=True)}")

    def _run_bound(self, node: int, work: Callable[[], Any], name: str) -> Any:
        """Run ``work`` on a fresh thread whose memory policy is bound to ``node``.

        Threads Mooncake starts from it inherit the policy, and the caller's own
        policy is never touched.
        """
        box: Dict[str, Any] = {}

        def target():
            try:
                try:
                    self._bind_thread(node)
                except OSError as error:
                    if error.errno in (errno.EPERM, errno.EACCES):
                        raise PermissionError(
                            error.errno,
                            f"{LOG_TAG}: binding a thread to NUMA node {node} was refused "
                            f"({error}); in a container, add --cap-add SYS_NICE or a seccomp "
                            "profile that allows set_mempolicy, get_mempolicy and mbind",
                        ) from error
                    raise
                box["result"] = work()
            except BaseException as error:  # noqa: BLE001 - re-raised on the caller
                box["error"] = error

        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        thread.join()
        if "error" in box:
            raise box["error"]
        return box.get("result")

    def _fit_late_auto(self, reg: _Registration, client: bool) -> bool:
        """Shrink an AUTO late share to what its NUMA node and the job can back.

        The AUTO total is split evenly over the sockets, but the memory already
        held on a socket need not be: lend less on the fuller socket instead of
        refusing. The socket keeps the per-GPU margin of this server's ranks it
        hosts on top of the headroom, so the share never fills it to the edge.
        Returns False when nothing is left to lend on this socket.
        Call with the node lock held.
        """
        auto = self.late_auto
        record = self.late_auto_record
        assert auto is not None and record is not None, "late AUTO share fitted before sizing"
        node = reg.share.numa_node
        buffer = self.local_buffer_size if client else 0
        obtainable, socket_room = self._socket_room(node, buffer)
        # An unreadable socket cannot keep its headroom checked: lend nothing.
        fits = [0 if socket_room is None else socket_room]
        bound = _job_bound(self._job_memory(), auto.job_memory_limit)
        if bound.limited:
            if bound.room is None:
                # Usage became unreadable since sizing: the bound cannot be
                # rechecked, so lend nothing rather than reuse the earlier plan.
                fits.append(0)
            else:
                # Keep the peak-process reserve the planned size was computed with.
                fits.append(bound.room - self._late_process_reserve() - buffer)
        # Mooncake bills whole slabs, so a share is sized by its rounded charge.
        fit = largest_granule_multiple(min(fits), auto.granularity)
        if fit >= reg.bytes:
            return True
        clamped = {
            "rank": self.rank,
            "local_rank": self.local_rank,
            "numa_node": node,
            "planned": reg.bytes,
            "bytes": fit,
            "node_obtainable": obtainable,
            **bound.record,
        }
        logger.warning(f"{LOG_TAG}_LATE_CLAMPED {json.dumps(clamped, sort_keys=True)}")
        reg.bytes = fit
        return fit > 0

    def _socket_room(self, node: int, buffer: int) -> Tuple[Optional[int], Optional[int]]:
        """(obtainable bytes, room left for an AUTO share) on NUMA node ``node``.

        The room keeps ``buffer``, the headroom and the per-GPU margin of this
        server's ranks on the socket free. Both are None when unreadable.
        """
        assert self.late_auto is not None
        obtainable = node_obtainable_bytes(self._meminfo(node))
        if obtainable is None:
            return None, None
        return obtainable, obtainable - buffer - NODE_HEADROOM_BYTES - self._socket_margin()

    def _open_client(self, reg: _Registration, fit: bool = False) -> None:
        with self._node_serialized():
            if fit:
                self._register_fitted(reg, True, lambda: self._open_client_locked(reg, auto=True))
            else:
                self._open_client_locked(reg)

    def _register_fitted(
        self, reg: _Registration, client: bool, register: Callable[[], None]
    ) -> None:
        """Fit an AUTO late share, then register it, refitting when room drops.

        Memory can be taken between the fit and the final headroom check, which
        refuses before allocating: refit to the new reading and try again, and
        skip the share if it still does not fit. Call with the node lock held.
        """
        last: Optional[_NoRoom] = None
        for _ in range(_LATE_FIT_ATTEMPTS):
            if not self._fit_late_auto(reg, client=client):
                return
            try:
                register()
                return
            except _NoRoom as error:
                last = error
        logger.warning(
            f"{LOG_TAG}: skipping the AUTO late share on rank {self.rank}, NUMA node "
            f"{reg.share.numa_node}: room kept shrinking before setup ({last})"
        )

    def _open_client_locked(self, reg: _Registration, auto: bool = False, spare: int = 0) -> None:
        if self.egm:
            self._open_egm_client_locked(reg)
            return
        node = reg.share.numa_node
        before = self._check_headroom(node, reg.bytes, client=True, auto=auto, spare=spare)
        hostname = self._hostname()
        started = time.monotonic()

        def work():
            store = self._store_factory()
            try:
                status = store.setup(
                    hostname,
                    self.metadata_server,
                    reg.bytes,
                    self.local_buffer_size,
                    self.protocol,
                    self.device_name,
                    self.master,
                )
                if status != 0:
                    raise RuntimeError(
                        f"{LOG_TAG}: MooncakeDistributedStore.setup failed with status {status} "
                        f"(master={self.master}, bytes={reg.bytes}, numa_node={node})"
                    )
            except BaseException:
                # A failed setup is never registered, so nothing else would
                # release what it allocated.
                with contextlib.suppress(Exception):
                    store.close()
                raise
            return store

        reg.store = self._run_bound(node, work, f"store-host-donor-{reg.phase}-n{node}")
        reg.segment_name = _segment_name(reg.store, hostname)
        with self._lock:
            self._registrations.append(reg)
        self._log_registered(reg, time.monotonic() - started, before)

    def _egm_live_clients(self) -> int:
        with self._lock:
            return sum(1 for r in self._registrations if r.own_client)

    def _open_egm_client_locked(self, reg: _Registration, auto: bool = False) -> None:
        """Open one client whose segment Mooncake allocates as EGM on the share's
        NUMA node. Call with the node lock held.

        An ``auto`` segment (an AUTO late share) also keeps the reserves its
        fit kept.
        """
        node = reg.share.numa_node
        requested = reg.bytes
        reg.bytes = egm_segment_bytes(reg.bytes)
        if self._egm_stop is None and self.measured is not None and self._uncharged_seen():
            # A donor of this job on the node already allocated memory its
            # cgroup misses: allocate no more against that reading.
            self.stop_lending("egm_uncharged")
        if self._egm_stop is not None:
            # Lending stops for good on this rank; the server keeps what it has.
            logger.warning(
                f"{EGM_TAG}: lending stopped ({self._egm_stop}); the {reg.phase} share of "
                f"{reg.bytes} bytes on NUMA node {node} is not lent"
            )
            return
        if 0 < reg.bytes < requested:
            logger.warning(
                f"{EGM_TAG}: the {reg.phase} share of {requested} bytes on NUMA node "
                f"{node} is rounded down to {reg.bytes} bytes, whole {EGM_ALIGN}-byte "
                "EGM segments"
            )
        if reg.bytes <= 0:
            if requested > 0:
                logger.warning(
                    f"{EGM_TAG}: the {reg.phase} share of {requested} bytes on NUMA node "
                    f"{node} is below one {EGM_ALIGN}-byte EGM segment; nothing is lent"
                )
            return
        if self._egm_live_clients() >= EGM_MAX_CLIENTS:
            raise RuntimeError(
                f"{EGM_TAG}: {EGM_MAX_CLIENTS} EGM clients already open on rank {self.rank}"
            )
        # An SSD-tier owner also allocates its staging buffer beside the segment.
        staging = ssd_staging_bytes() if self.ssd_tier is not None else 0
        # Read before the room check, so the check sees the newest usage.
        job_before_info = self._job_memory()
        job_before = job_before_info.get("nonfile")
        before = self._check_headroom(node, reg.bytes + staging, client=True, auto=auto)
        hostname = reg.hostname or self._hostname()
        config = egm_setup_config(
            hostname=hostname,
            master=self.master,
            size=reg.bytes,
            numa_node=node,
            metadata_server=self.metadata_server,
        )
        if not self._hold_pending_stop():
            # Like a node lock that cannot be taken: refuse rather than lend unseen.
            raise RuntimeError(
                f"{EGM_TAG}: the job's pending-stop file cannot be held; the {reg.phase} "
                f"share on NUMA node {node} is not lent"
            )
        started = time.monotonic()

        def reserve() -> bool:
            # Reserved on the bound thread with the store built: a refused
            # bind or a failed constructor leaves the SSD room to the next owner.
            if self.ssd_tier is None:
                return True
            tier, record = reserve_ssd_capacity(self.ssd_tier, reg.bytes)
            record.update(rank=self.rank, phase=reg.phase, numa_node=node, staging=staging)
            if not tier:
                # A DRAM-only owner drops what it evicts instead of moving it to SSD.
                late = _egm_kind(reg.phase) == "late"
                record["action"] = "skip" if late else "fail"
                logger.warning(f"{EGM_TAG}_SSD_OWNER_MISSING {json.dumps(record, sort_keys=True)}")
                if not late:
                    raise RuntimeError(
                        f"{EGM_TAG}: the {reg.phase} owner on NUMA node {node} gets no SSD "
                        f"tier: the ledger under {self.ssd_tier.root} has "
                        f"{record['available']} bytes of room"
                    )
                return False
            config.update(tier)
            logger.info(f"{EGM_TAG}_SSD_OWNER {json.dumps(record, sort_keys=True)}")
            return True

        def work():
            store = self._store_factory()
            reserved = False
            try:
                reserved = reserve()
            finally:
                if not reserved:
                    with contextlib.suppress(Exception):
                        store.close()
            if not reserved:
                return None
            with _EGM_STATE_LOCK:
                _EGM_STATE["clients"] += 1
            try:
                try:
                    status = store.setup(config)
                except Exception as error:
                    # A raise may still have kept memory, like a failed status.
                    raise EgmSetupError(
                        f"{EGM_TAG}: EGM setup raised {type(error).__name__}: {error} "
                        f"(bytes={reg.bytes}, numa_node={node}); no RDMA fallback"
                    ) from error
                if status != 0:
                    raise EgmSetupError(
                        f"{EGM_TAG}: EGM setup failed with status {status} (master="
                        f"{self.master}, bytes={reg.bytes}, numa_node={node}); no RDMA fallback"
                    )
            except BaseException:
                with contextlib.suppress(Exception):
                    store.close()
                self._egm_stop, self._egm_held_stop = self._egm_stop or "egm_setup_failed", True
                self._publish_uncharged()  # a failed setup may keep memory the cgroup misses
                raise
            return store

        try:
            reg.store = self._run_bound(node, work, f"store-host-donor-{reg.phase}-n{node}")
        except Exception:  # an interrupt may leave the setup running: kept
            self._release_pending_stop()  # e.g. a bind refusal; a failed setup keeps it
            raise
        if reg.store is None:  # no setup attempted (DRAM-only late owner skipped)
            self._release_pending_stop()
            return
        reg.segment_name = _segment_name(reg.store, hostname)
        with self._lock:
            self._registrations.append(reg)
        stop_before = self._egm_stop
        job_after_info = self._job_memory()
        job_after = job_after_info.get("nonfile")
        appeared = (job_before_info.get("limit") is None) != (job_after_info.get("limit") is None)
        if appeared or (
            job_before is not None
            and job_after is not None
            and job_after_info.get("path") != job_before_info.get("path")
        ):
            # Usage from two cgroups is not comparable: the charge is unknown.
            job_before = job_after = None
            if self._egm_stop is None:
                self._egm_stop = "egm_unmeasured"
        cgroup_delta = None if job_before is None or job_after is None else job_after - job_before
        # Memory the driver pooled earlier was charged when it left the node;
        # only memory that leaves the node uncharged is a shortfall.
        was = node_obtainable_bytes(before)
        now = node_obtainable_bytes(self._meminfo(node))
        node_taken = None if was is None or now is None else was - now
        egm = {"cgroup_delta": cgroup_delta, "node_taken": node_taken}
        if node_taken is None and self._egm_stop is None:
            # No node reading: nothing this donor lends can be measured.
            self._egm_stop = "egm_unmeasured"
        limited = (
            job_before_info.get("limit") is not None or job_after_info.get("limit") is not None
        )
        if cgroup_delta is None and limited and self._egm_stop is None:
            # Its charge could not be read under a cgroup limit: lend no more
            # on memory that cannot be measured, and neither may the job's
            # other measured donors on the node.
            self._egm_stop = "egm_unmeasured"
        # Judged against the segment's own size, so a small change in usage
        # elsewhere cannot trip it.
        try:
            threshold = EGM_CHARGED_FRACTION * reg.bytes
            if (
                cgroup_delta is not None
                and node_taken is not None
                and min(node_taken, reg.bytes + staging) - max(0, cgroup_delta) >= threshold
            ):
                if self.late_auto is None and self.measured is None:
                    # A fixed late share is checked against its NUMA node's free
                    # memory, which does see this memory, and memory the job
                    # cgroup does not see cannot get the job OOM-killed: lend on.
                    log = logger.warning
                    self._publish_fixed_uncharged(job_after_info.get("path"))
                else:
                    # An AUTO or measured late share is sized from the job cgroup,
                    # which would miss this memory: stop lending rather than lend
                    # into it twice.
                    self._egm_stop = "egm_uncharged"
                    self._mark_uncharged()
                    if self.measured is None:  # an AUTO donor: other servers' measured donors
                        self._publish_fixed_uncharged(job_after_info.get("path"))
                    log = logger.error
                log(
                    f"{EGM_TAG}_UNCHARGED "
                    + json.dumps({"rank": self.rank, "phase": reg.phase, **egm}, sort_keys=True)
                )
            # Logged after the stop is set, so a logging failure cannot skip it.
            self._log_registered(reg, time.monotonic() - started, before, egm=egm)
        finally:
            # Published even if a log line fails. An unmeasured segment is
            # published like an uncharged one: the job's other measured donors
            # must not lend into it either.
            own = stop_before is None and self._egm_stop in ("egm_uncharged", "egm_unmeasured")
            self._egm_held_stop |= own
            if (
                self.measured is not None
                and stop_before is None
                and self._egm_stop in ("egm_uncharged", "egm_unmeasured")
            ):
                # A startup segment the job's other servers cannot learn of fails
                # startup; a late one has stopped this donor's lending already.
                self._publish_uncharged(required=_egm_kind(reg.phase) != "late")
            self._release_pending_stop()

    def check_store_pool(self, master: str, metadata_server: str) -> None:
        """Raise unless ``master`` and ``metadata_server``, the KV connector's
        pool, are this donor's. The master compares however its host is
        spelled, as the pool checks compare it."""
        if not _same_master(master, self.master) or metadata_server != self.metadata_server:
            raise RuntimeError(
                f"{EGM_TAG}: the KV connector uses pool (master={master!r}, "
                f"metadata={metadata_server!r}) but the store host donor serves "
                f"(master={self.master!r}, metadata={self.metadata_server!r})"
            )

    def adopt_store_segment(
        self, size: int, master: str, metadata_server: str, hostname: Optional[str] = None
    ) -> int:
        """Provide this rank's KV connector segment as an EGM client on the rank's
        own NUMA node, in place of the connector mounting it. Returns the bytes.

        Over NVLink the connector's own segment would be plain host memory its
        peers cannot reach. ``master`` and ``metadata_server`` name the
        connector's pool, which must be the donor's.
        """
        if not self.egm:
            raise RuntimeError(f"{EGM_TAG}: segment adoption needs protocol {EGM_PROTOCOL!r}")
        self.check_store_pool(master, metadata_server)
        if not self.numa_nodes:
            raise RuntimeError(f"{EGM_TAG}: segment adoption needs the NUMA node list")
        # Ranks fill the sockets in order. When the socket count does not
        # divide the rank count, this socket can differ from the one whose
        # share the rank registers in `plan_shares`.
        node = self.numa_nodes[self.local_rank * len(self.numa_nodes) // self.local_size]
        # Under the connector's address when it sets one, as its own mount would.
        reg = _Registration("startup_adopted", DonorShare(node, size, 0), size, hostname=hostname)
        with self._node_serialized():
            # The late shares' check: a peer's stop can come after startup.
            if not self._stop_if_marked_locked(reg):
                self._open_client_locked(reg)
        if reg not in self._registrations:
            if self._egm_stop is not None:
                # Lending stopped: this rank's connector provides no segment.
                return 0
            raise RuntimeError(
                f"{EGM_TAG}: store segment of {size} bytes rounds to nothing at "
                f"{EGM_ALIGN} bytes per segment"
            )
        return reg.bytes

    def _mount_on(self, base: _Registration, reg: _Registration, fit: bool = False) -> None:
        with self._node_serialized():
            if fit:
                self._register_fitted(
                    reg, False, lambda: self._mount_on_locked(base, reg, auto=True)
                )
            else:
                self._mount_on_locked(base, reg)

    def _mount_on_locked(self, base: _Registration, reg: _Registration, auto: bool = False) -> None:
        if self.egm:
            raise RuntimeError(f"{EGM_TAG}: every EGM segment needs its own client")
        node = reg.share.numa_node
        before = self._check_headroom(node, reg.bytes, auto=auto)
        started = time.monotonic()
        store = base.store

        def work():
            return store.allocate_and_mount_segment(reg.bytes, self.protocol, f"cpu:{node}")

        result = self._run_bound(node, work, f"store-host-donor-{reg.phase}-n{node}")
        ids = result.get("segment_ids") if isinstance(result, dict) else None
        if isinstance(ids, list):
            reg.segment_ids = [str(i) for i in ids]
        ok = (
            isinstance(result, dict)
            and type(result.get("ret")) is int
            and result["ret"] == 0
            and type(result.get("allocated_size")) is int
            # Mooncake rounds a mount up to whole slabs.
            and reg.bytes <= result["allocated_size"] < reg.bytes + SLAB_BYTES
            and isinstance(ids, list)
            and ids
            and all(isinstance(i, str) and i for i in ids)
            and len(set(ids)) == len(ids)
        )
        reg.store = store
        reg.own_client = False
        reg.segment_name = base.segment_name
        if ok:
            reg.bytes = result["allocated_size"]
        if not ok:
            if reg.segment_ids:
                # Registered something we cannot account for: retire it.
                with self._lock:
                    self._registrations.append(reg)
                self._retire(reg)
            raise RuntimeError(f"{LOG_TAG}: allocate_and_mount_segment failed: {result!r}")
        with self._lock:
            self._registrations.append(reg)
        self._log_registered(reg, time.monotonic() - started, before)

    def _retire(self, reg: _Registration) -> bool:
        status: Any = 0
        segment_ids = list(reg.segment_ids)
        try:
            if reg.own_client:
                if reg.store is not None:
                    status = reg.store.close()
            else:
                # One call per segment: a batch can free some and still fail,
                # and a retry must not name the ones already gone.
                for segment_id in list(reg.segment_ids):
                    status = reg.store.unmount_and_free_segment([segment_id], 0)
                    if status not in (0, None):
                        break
                    reg.segment_ids.remove(segment_id)
        except Exception as error:  # noqa: BLE001 - reported, memory retained
            status = f"{type(error).__name__}: {error}"
        ok = status in (0, None)
        # Mooncake's close() clears the native client even when it fails, so
        # a failed close is final: nothing is left to retry.
        terminal = reg.own_client and not ok and not isinstance(status, str)
        record = {
            "phase": reg.phase,
            "rank": self.rank,
            "numa_node": reg.share.numa_node,
            "bytes": reg.bytes,
            "segment": reg.segment_name,
            "segment_ids": segment_ids,
            "pending_segment_ids": reg.segment_ids,
            "status": str(status),
            "ok": ok,
        }
        if self.egm:
            # The driver does not hand closed EGM back to the job promptly.
            record.update(memory="egm", held_until_exit=True)
        if ok:
            logger.info(f"{LOG_TAG}_RETIRED {json.dumps(record, sort_keys=True)}")
            with self._lock:
                if reg in self._registrations:
                    self._registrations.remove(reg)
        else:
            logger.error(
                f"{LOG_TAG}_RETIRE_FAILED {json.dumps(record, sort_keys=True)}; "
                "memory retained until process exit"
            )
            if terminal:
                with self._lock:
                    if reg in self._registrations:
                        self._registrations.remove(reg)
        return ok

    def _base_for(self, node: int) -> Optional[_Registration]:
        with self._lock:
            for reg in self._registrations:
                if reg.phase == "startup" and reg.share.numa_node == node:
                    return reg
        return None

    # -- startup ------------------------------------------------------------

    def _late_auto_head(self) -> tuple:
        """(head, basis) for AUTO sizing, decided once so startup and late agree."""
        assert self.late_auto is not None
        if self._late_auto_role is None:
            self._late_auto_role = self._head_role(self.master, self.late_auto.head_hosts)
        return self._late_auto_role

    def _late_auto_upper_bound(self) -> int:
        """This worker's AUTO late total before the job-room cap; 0 when nothing can be lent."""
        auto = self.late_auto
        assert auto is not None
        head, _ = self._late_auto_head()
        startup_per_gpu = -(-self.startup_per_node // self.local_size)
        worker = max(0, late_auto_per_gpu(auto, head) - startup_per_gpu) * self.local_size
        count = len(self.numa_nodes)
        return largest_granule_multiple(worker // count, auto.granularity) * count

    def _register_startup(self) -> None:
        # A late segment mounted on the same client needs that client even
        # when the startup share is zero. Under late_auto the late size is
        # unknown until after warmup, but its upper bound tells whether any
        # late share can follow.
        late_pending = self.late_mode != "new_client" and (
            self.measured is not None
            or (
                self.late_auto is not None
                and self.late_auto_record is None
                and self._late_auto_upper_bound() > 0
            )
        )
        for share in self.shares:
            if self._stop.is_set():
                return
            needs_client = (
                share.startup_bytes > 0
                or (share.late_bytes > 0 and self.late_mode == "same_client")
                or late_pending
            )
            if not needs_client:
                continue
            reg = _Registration("startup", share, share.startup_bytes)
            if (
                share.startup_bytes > 0
                or (share.late_bytes > 0 and self.late_mode == "same_client")
                or self.measured is not None
            ):
                self._open_client(reg)
                continue
            # Only an AUTO late share needs this client: open it only when its
            # socket and the job can back its transfer buffer and one granule.
            with self._node_serialized():
                if not self._late_auto_bootstrap_fits(share.numa_node):
                    continue
                try:
                    # Recheck what the fit kept, plus the granule it left to lend.
                    granule = smallest_share(self.late_auto.granularity)
                    self._open_client_locked(reg, auto=True, spare=granule)
                except _NoRoom as error:
                    # Model loading runs alongside and took the room since the
                    # fit: defer this optional client the same way.
                    logger.info(
                        f"{LOG_TAG}: not opening a startup client for the AUTO late share "
                        f"on rank {self.rank}: {error}"
                    )

    def _late_auto_bootstrap_fits(self, node: int) -> bool:
        """Whether a client opened only for an AUTO late share fits now.

        That client's transfer buffer is allocated at startup, before the late
        share is sized, so its NUMA node and the job bound must both hold it
        with the reserves the late fit keeps, plus one granule to lend.
        Otherwise the late share gets a fitted client of its own once room
        appears. Call with the node lock held.
        """
        auto = self.late_auto
        assert auto is not None
        granule = smallest_share(auto.granularity)
        short = []
        _, socket_room = self._socket_room(node, self.local_buffer_size)
        if socket_room is None or socket_room < granule:
            short.append(f"NUMA node {node}")
        bound = _job_bound(self._job_memory(), auto.job_memory_limit)
        if bound.limited:
            if (
                bound.room is None
                or bound.room - self._late_process_reserve() < self.local_buffer_size + granule
            ):
                short.append("the job bound")
        if short:
            logger.info(
                f"{LOG_TAG}: not opening a startup client for the AUTO late share on rank "
                f"{self.rank}: {' and '.join(short)} cannot back its "
                f"{self.local_buffer_size / _GIB:.2f} GiB transfer buffer and one granule"
            )
        return not short

    def _late_base(self, node: int) -> Optional[_Registration]:
        """The client a late segment on ``node`` mounts on, or None for a new client."""
        if self.late_mode == "new_client":
            return None
        base = self._base_for(node)
        if self.late_mode == "same_client":
            if base is None and (self.late_auto is not None or self.measured is not None):
                # The AUTO startup client was not opened (no room for it):
                # a late share that fits now gets a client of its own.
                return None
            if base is None:
                raise RuntimeError(
                    f"{LOG_TAG}: no startup client on NUMA node {node} for the late segment"
                )
            return base
        # auto: reuse the startup client when its bindings can mount more.
        if base is not None and callable(getattr(base.store, "allocate_and_mount_segment", None)):
            return base
        return None

    def start_startup(self) -> None:
        """Begin the startup registrations on a background thread."""
        if self._startup_thread is not None:
            raise RuntimeError(f"{LOG_TAG}: startup already started")
        if self.measured is not None:
            # Co-located workers see each other's GPUs before any of them
            # lends, and a rank without a share can still adopt its
            # connector's EGM segment, which must be published if uncharged.
            self._auto_register_unit()
        if not self.shares:
            return

        def target():
            try:
                self._register_startup()
            except _Stopped:
                return
            except BaseException as error:  # noqa: BLE001 - surfaced by wait_startup
                self._startup_error = error
                logger.error(f"{LOG_TAG}_FAILED phase=startup rank={self.rank}: {error}")

        self._startup_thread = threading.Thread(
            target=target, name="store-host-donor-startup", daemon=True
        )
        self._startup_thread.start()

    def wait_startup(self, timeout: Optional[float] = STARTUP_TIMEOUT_S) -> None:
        """Join the startup thread and raise its error, if any.

        Raises TimeoutError if it is still running after ``timeout`` seconds;
        the donor then stays open, since the registration can still finish.
        """
        thread = self._startup_thread
        if thread is not None:
            thread.join(timeout)
            if thread.is_alive():
                raise TimeoutError(
                    f"{LOG_TAG}: startup registration still running after {timeout} s"
                )
        if self._startup_error is not None:
            raise RuntimeError(f"{LOG_TAG}: startup registration failed") from self._startup_error

    # -- late -----------------------------------------------------------------

    def _resolve_late_auto(self) -> None:
        """Turn ``late_auto`` into this rank's late shares (once, after warmup)."""
        auto = self.late_auto
        if auto is None or self.late_auto_record is not None:
            return
        head, basis = self._late_auto_head()
        # The startup share already counts against the same per-GPU budget.
        startup_per_gpu = -(-self.startup_per_node // self.local_size)
        per_gpu = max(0, late_auto_per_gpu(auto, head) - startup_per_gpu)
        worker = per_gpu * self.local_size
        bound = _job_bound(self._job_memory(), auto.job_memory_limit)
        peak = auto.head_process_peak_per_gpu if head else auto.process_peak_per_gpu
        room = None
        planned = worker
        if bound.room is None:
            # Without a job bound and its current usage nothing caps the
            # donation: lend nothing rather than assume room.
            worker = 0
        else:
            # Room under the job bound, reserving this worker's full peak process
            # memory and margin on top of what is held now.
            room = max(0, bound.room - self.local_size * (peak + auto.margin_per_gpu))
            worker = min(worker, room)
        count = len(self.numa_nodes)
        # Each socket's share is charged in whole slabs, which must fit its
        # part of the budget too.
        total = largest_granule_multiple(worker // count, auto.granularity) * count
        late = {
            s.numa_node: s.late_bytes
            for s in plan_shares(0, total, self.numa_nodes, self.local_rank, self.local_size)
        }
        self.shares = [
            DonorShare(
                numa_node=s.numa_node,
                startup_bytes=s.startup_bytes,
                late_bytes=late.get(s.numa_node, 0),
            )
            for s in self.shares
        ]
        self.late_auto_record = {
            "rank": self.rank,
            "local_rank": self.local_rank,
            "local_size": self.local_size,
            "host": socket.gethostname(),
            "head": head,
            "head_basis": basis,
            "budget_per_gpu": auto.host_budget_per_gpu,
            "store_per_gpu": auto.store_per_gpu,
            "process_peak_per_gpu": peak,
            "margin_per_gpu": auto.margin_per_gpu,
            "late_per_gpu": per_gpu,
            "worker_late": total,
            "worker_late_gib": round(total / _GIB, 3),
            **bound.record,
            "job_room": room,
            "job_bound_known": bound.room is not None,
            "capped_by_job_limit": room is None or room < per_gpu * self.local_size,
            "owned": {str(node): size for node, size in late.items()},
            "startup_per_gpu": startup_per_gpu,
            "per_gpu_total_gib": round(
                (auto.store_per_gpu + peak + startup_per_gpu + total / self.local_size) / _GIB, 3
            ),
        }
        if self.egm:
            self.late_auto_record["memory"] = "egm"
        line = f"{LOG_TAG}_LATE_AUTO {json.dumps(self.late_auto_record, sort_keys=True)}"
        if planned > 0 and total == 0:
            why = bound.unreadable or "the job's memory bound"
            logger.warning(f"{line}; nothing is lent: limited by {why}")
        else:
            logger.info(line)

    def check_bindable(self) -> None:
        """Bind a short-lived thread to every NUMA node this rank owns a share on.

        Runs before model load, so a container without the capability fails
        there rather than after warmup. Every AUTO share owner is probed: its
        late size is known only after warmup. An EGM late share that spills
        onto another NUMA node skips a node it cannot bind to.
        """
        for share in self.shares:
            auto = self.late_auto is not None or self.measured is not None
            if share.startup_bytes > 0 or share.late_bytes > 0 or auto:
                self._run_bound(
                    share.numa_node, lambda: None, f"store-host-donor-probe-n{share.numa_node}"
                )

    def check_job_bound(self) -> None:
        """Refuse an AUTO late size that no memory bound can cap."""
        if self.late_auto is None:
            return
        bound = _job_bound(self._job_memory(), self.late_auto.job_memory_limit)
        if not bound.limited:
            raise ValueError(
                f"{LOG_TAG}: late_size_per_node 'auto' needs a memory bound, and this job has "
                "no cgroup v2 memory.max: set store_host_donor.late_auto.job_memory_limit"
            )
        if bound.room is None:
            raise ValueError(f"{LOG_TAG}: late_size_per_node 'auto' cannot read {bound.unreadable}")

    def _register_late_now(self) -> None:
        if self.egm:
            with self._lock:
                # An EGM late pass runs once, claimed before it starts: an
                # overlapping or later pass never lends a share again.
                if self._egm_late_claimed:
                    return
                self._egm_late_claimed = True
        # Sockets whose late registration did not finish: their clients may
        # hold a registration we cannot account for, so they are kept.
        unfinished = set()
        try:
            self._resolve_late_auto()
            for share in self.shares:
                if share.late_bytes <= 0 or self._stop.is_set():
                    continue
                reg = _Registration("late", share, share.late_bytes)
                unfinished.add(share.numa_node)
                base = self._late_base(share.numa_node)
                # Only an AUTO size may shrink; a fixed size is refused when it
                # does not fit, except over EGM, which lends what fits.
                fit = self.late_auto is not None
                if base is not None:
                    self._mount_on(base, reg, fit=fit)
                elif self.egm:
                    lending = self._open_egm_late(reg, fit=fit)
                    unfinished.discard(share.numa_node)
                    if not lending:
                        break
                    continue
                else:
                    self._open_client(reg, fit=fit)
                unfinished.discard(share.numa_node)
        finally:
            # Also after another socket's error: the pass does not run again.
            if not self._stop.is_set():
                self._retire_idle_clients(keep=unfinished)
        self._late_done = True

    def _open_egm_late(self, reg: _Registration, fit: bool) -> bool:
        """Lend a planned late share as EGM (see `_lend_egm_locked`). Returns
        False once lending on this rank has stopped for good."""
        if self._egm_stop is not None:
            # The server keeps its startup capacity; only lending stops.
            logger.warning(
                f"{EGM_TAG}: lending stopped ({self._egm_stop}); the {reg.phase} share on "
                f"NUMA node {reg.share.numa_node} and the late shares after it are not lent"
            )
            return False
        with self._node_serialized():
            if self._stop_if_marked_locked(reg):
                return False
            # An AUTO share is clamped per node in the lend (`_egm_room`), so a
            # socket without room passes the rest to the others.
            self._lend_egm_locked(reg.phase, reg.share.numa_node, reg.bytes, auto=fit)
        return self._egm_stop is None

    def set_egm_scope(self, scope: str) -> None:
        """Name the lending permit this server's ranks on the node share.

        Every rank of the server on the node passes the same ``scope``, agreed
        at startup. Under an AUTO late size the first call issues the permit:
        a file beside the node lock that an uncharged segment revokes, so the
        stop reaches the others whether or not their setups run at the same
        time. A later call never issues it again. A rank that cannot issue
        it lends no AUTO share.
        """
        self._egm_scope = scope
        if (self.late_auto is None and self.measured is None) or self._permit_issued:
            return
        self._permit_issued = True
        permit, _ = self._lend_permit()
        if permit is None:
            return
        try:
            # Under the node lock, which also creates its directory.
            with self._node_serialized():
                # Created anew, never opened if present: the directory is
                # shared with other accounts.
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_NONBLOCK
                os.close(os.open(permit, flags, 0o644))
        except FileExistsError:
            pass
        except (OSError, RuntimeError) as error:
            self._permit_failed = True
            logger.error(f"{EGM_TAG}: cannot write {permit}, so no AUTO share is lent: {error}")

    def _lend_permit(self) -> Tuple[Optional[str], Optional[str]]:
        """The permit file beside the node lock and the file that revokes it,
        or Nones without a lock or a scope."""
        lock_path = self._node_lock_path
        if lock_path == "":
            lock_path, _ = node_lock_path()
        if not lock_path or not self._egm_scope:
            return None, None
        digest = hashlib.sha256(self._egm_scope.encode()).hexdigest()[:32]
        directory = os.path.dirname(lock_path)
        return (
            os.path.join(directory, f"egm-permit-{digest}"),
            os.path.join(directory, f"egm-revoked-{digest}"),
        )

    def _mark_uncharged(self) -> None:
        """Tell this server's other ranks on the node to stop lending: remove
        the permit and leave the revocation, either of which stops them. Call
        with the node lock held."""
        permit, revoked = self._lend_permit()
        if permit is None:
            return
        errors = []
        try:
            os.unlink(permit)
        except FileNotFoundError:
            pass
        except OSError as error:
            errors.append(error)
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_NONBLOCK
            os.close(os.open(revoked, flags, 0o644))
        except FileExistsError:
            pass
        except OSError as error:
            errors.append(error)
        if len(errors) == 2:
            logger.error(
                f"{EGM_TAG}: cannot remove {permit} nor write {revoked}, so peers may keep "
                f"lending: {errors}"
            )

    def _release_permit(self) -> None:
        """Remove this server's permit files on the node at shutdown, best effort.

        Both files go under the node lock, which every AUTO permit check
        holds, so a peer never sees the permit without its revocation. The
        revocation goes only once the permit is gone.
        """
        if not self._permit_issued:
            return
        permit, revoked = self._lend_permit()
        if permit is None:
            return
        try:
            # The stop event is already set at shutdown, so the wait gets its
            # own deadline, well inside the worker shutdown budget.
            with node_lock(self._node_lock_path, _Deadline(_PERMIT_RELEASE_WAIT_S)):
                try:
                    os.unlink(permit)
                except FileNotFoundError:
                    pass
                except OSError:
                    return
                with contextlib.suppress(OSError):
                    os.unlink(revoked)
        except (OSError, RuntimeError, _Stopped) as error:
            logger.warning(
                f"{EGM_TAG}: leaving {permit} and {revoked} in place: "
                f"{str(error) or 'the node lock stayed busy'}"
            )

    def _stop_if_marked_locked(self, reg: _Registration) -> bool:
        """Stop lending if a rank of this server marked an uncharged segment on
        the node, and say so for ``reg``. Call with the node lock held.

        Another rank's uncharged segment makes the cgroup room this rank would
        read too high, so its next setup, late or adopted, lends nothing.
        """
        if not self._uncharged_marked():
            return False
        self.stop_lending("egm_uncharged")
        logger.warning(
            f"{EGM_TAG}: a segment on this node left the job cgroup uncharged; the "
            f"{reg.phase} share on NUMA node {reg.share.numa_node} is not lent"
        )
        return True

    def _uncharged_marked(self) -> bool:
        """Whether this rank may no longer lend AUTO shares: it could not issue
        the permit, a rank of this server on the node revoked it, or it cannot
        be read. Call with the node lock held.

        Only an AUTO late size, which comes from the job cgroup, needs the
        permit; a fixed one is checked against the node's free memory.
        """
        permit, revoked = self._lend_permit()
        # A measured late size also comes from the job cgroup (this PR), so a
        # measured donor takes the permit as an AUTO one does.
        if (self.late_auto is None and self.measured is None) or permit is None:
            return False
        if self._permit_failed:
            return True
        try:
            os.lstat(permit)
        except OSError:
            # Missing, or unreadable: fail closed.
            return True
        try:
            os.lstat(revoked)
        except FileNotFoundError:
            return False
        except OSError:
            return True
        return True

    def _lend_egm_locked(
        self,
        phase: str,
        home: int,
        planned: int,
        auto: bool = False,
        on_lent: Optional[Callable[[int], None]] = None,
    ) -> Dict[str, Any]:
        """Lend ``planned`` bytes of EGM, starting on NUMA node ``home``, as one
        or more segments. Call with the node lock held.

        Each setup asks for what is left of the plan, clamped to the room the
        node's checks accept; a node without room, or one this rank cannot
        bind to, passes the rest to the other NUMA nodes. A failed setup, or
        an error after a segment registered, ends all EGM lending on this
        rank for the run (``egm_setup_failed``): its other shares stay unlent,
        and nothing is retried. Memory the failed setup took, at most its
        size, stays with the process and is not lent, so the job still grows
        by at most ``planned``.

        ``on_lent`` gets the bytes of each segment once it is registered. For
        such a measured lend of an SSD-tier owner, whose caller took one
        staging buffer out of ``planned``, every further segment's own staging
        buffer comes out of the rest of the plan too.
        Returns the summary that is also logged.
        """
        align = EGM_ALIGN
        staging = ssd_staging_bytes() if on_lent is not None and self.ssd_tier is not None else 0
        requested = max(0, planned)
        planned = requested // align * align
        if requested and not planned:
            logger.warning(
                f"{EGM_TAG}: the {phase} share of {requested} bytes is below one "
                f"{align}-byte EGM segment; nothing is lent"
            )
        nodes = [home] + [n for n in self.numa_nodes if n != home]
        lent = 0
        failed: Optional[Dict[str, Any]] = None
        segments: List[Dict[str, Any]] = []
        refused: List[Dict[str, Any]] = []
        for node in nodes:
            while planned - lent >= align and not self._stop.is_set():
                if self._egm_stop is None and self._egm_live_clients() >= EGM_MAX_CLIENTS:
                    self._egm_stop = "egm_client_cap"
                if self._egm_stop is not None:
                    break
                size = planned - lent - staging * len(segments)
                if size < align:
                    break
                room = self._egm_room(node, auto)
                if room is not None:
                    size = min(size, room)
                # `_resolve_late_auto` already split an AUTO share in whole
                # granules; each segment is whole EGM segments only.
                size = max(0, size) // align * align
                if size < align:
                    break
                reg = _Registration(phase, DonorShare(node, 0, size), size)
                try:
                    self._open_egm_client_locked(reg, auto=auto)
                except EgmSetupError as error:
                    failed = {"numa_node": node, "bytes": size, "error": str(error)}
                    if self._egm_stop is None:
                        self._egm_stop = "egm_setup_failed"
                    break
                except (RuntimeError, OSError) as error:
                    if reg in self._registrations:
                        # Raised after the segment registered: it is lent, and
                        # the error ends the rank's lending like a failure.
                        lent += reg.bytes
                        segments.append(
                            {"numa_node": node, "bytes": reg.bytes, "segment": reg.segment_name}
                        )
                        failed = {"numa_node": node, "bytes": size, "error": str(error)}
                        if self._egm_stop is None:  # its charge is unmeasured: published
                            self._egm_stop, self._egm_held_stop = "egm_setup_failed", True
                        if on_lent is not None:  # publishes the stop under the node lock
                            on_lent(reg.bytes)
                        break
                    # Headroom, cgroup or client-cap refusals, or a node this
                    # rank cannot bind to: this node takes no more now.
                    refused.append({"numa_node": node, "bytes": size, "error": str(error)})
                    break
                if reg not in self._registrations:
                    break
                lent += reg.bytes
                segments.append(
                    {"numa_node": node, "bytes": reg.bytes, "segment": reg.segment_name}
                )
                if on_lent is not None:
                    on_lent(reg.bytes)
            if failed is not None or self._egm_stop is not None or planned - lent < align:
                break
        summary = {
            "rank": self.rank,
            "phase": phase,
            "home": home,
            "planned": planned,
            "lent": lent,
            "short": planned - lent,
            "segments": segments,
            "refused": refused,
            "failed": failed,
            "egm_stop": self._egm_stop,
        }
        line = f"{EGM_TAG}_LATE_LEND {json.dumps(summary, sort_keys=True)}"
        if failed or refused or summary["short"] >= align:
            logger.warning(line)
        else:
            logger.info(line)
        return summary

    def _retire_idle_clients(self, keep: Set[int]) -> None:
        """Close a startup client that lends nothing and holds no late segment.

        A client opened only for an AUTO late share keeps its transfer buffer
        even when the late pass found no room for that share. The pass runs
        once, so release such a client when it ends, except on the sockets in
        ``keep``, whose late registration did not finish.
        """
        with self._lock:
            regs = list(self._registrations)
        for reg in regs:
            if (
                reg.share.numa_node not in keep
                and reg.phase == "startup"
                and reg.bytes == 0
                and reg.own_client
                and not any(other.store is reg.store and not other.own_client for other in regs)
            ):
                logger.info(
                    f"{LOG_TAG}: closing the idle startup client on rank {self.rank}, NUMA node "
                    f"{reg.share.numa_node}: the late pass lent nothing on it"
                )
                self._retire(reg)

    @property
    def has_late(self) -> bool:
        if self.measured is not None:
            return bool(self.shares)
        if self.late_auto is not None and self.late_auto_record is None:
            return True
        return any(share.late_bytes > 0 for share in self.shares)

    def register_late(self) -> None:
        """Register the late portion now (after warmup, before serving).

        Raises TimeoutError once a setup or mount has run with the node lock
        held for over ``STARTUP_TIMEOUT_S`` seconds (time queued behind other
        owners does not count). The donor then stays open, since the
        registration can still finish, as after a startup timeout, and a
        second call raises while it runs. Over EGM the late pass runs once,
        so a call after it ran raises RuntimeError too. The measured mode
        starts its background lending instead.
        """
        self.wait_startup()
        if self.measured is not None:
            self._auto_start()
            return
        box: Dict[str, BaseException] = {}

        def target():
            try:
                self._register_late_now()
            except _Stopped:
                return
            except BaseException as error:  # noqa: BLE001 - re-raised on the caller
                box["error"] = error

        thread = threading.Thread(target=target, name="store-host-donor-late", daemon=True)
        with self._lock:
            # close() joins only the newest late thread: never replace one that
            # is still running (a timed-out registration that can still finish).
            if self._late_thread is not None and (
                self._late_thread.is_alive() or (self.egm and self._late_thread.ident is None)
            ):
                # An EGM thread assigned but not started is in progress too.
                raise RuntimeError(f"{LOG_TAG}: a late registration is still running")
            if self.egm and self._late_thread is not None:
                # The EGM late pass is launched once; its thread is never replaced.
                raise RuntimeError(f"{LOG_TAG}: the EGM late registration already ran")
            self._late_thread = thread
        try:
            thread.start()
        except BaseException:
            with self._lock:
                self._late_thread = None
            raise
        timeout = STARTUP_TIMEOUT_S
        # Only time spent holding the node lock counts: waiting for other
        # owners' registrations is already bounded per holder by the lock.
        while thread.is_alive():
            thread.join(_LOCK_POLL_S)
            since = self._held_since
            if thread.is_alive() and since is not None and time.monotonic() - since > timeout:
                raise TimeoutError(
                    f"{LOG_TAG}: late registration still running after {timeout:g} s"
                )
        if "error" in box:
            raise box["error"]

    def schedule_late(self) -> None:
        """Register the late portion ``late_delay_seconds`` from now, in the background."""
        self.wait_startup()
        if self.measured is not None:
            self._auto_start()
            return
        if not self.has_late:
            return

        def target():
            try:
                if self._stop.wait(self.late_delay_seconds):
                    return
                self._register_late_now()
            except _Stopped:
                return
            except BaseException as error:  # noqa: BLE001 - nobody to raise to
                self._late_error = error
                logger.error(f"{LOG_TAG}_FAILED phase=late rank={self.rank}: {error}")

        thread = threading.Thread(target=target, name="store-host-donor-late", daemon=True)
        with self._lock:
            if self.egm and (self._egm_late_claimed or self._late_thread is not None):
                # The EGM late pass is launched once; replacing its thread,
                # started or not, would hide it from close().
                return
            self._late_thread = thread
        try:
            thread.start()
        except BaseException:
            # Never started: close() must not wait on it, so the startup
            # registrations stay releasable.
            with self._lock:
                self._late_thread = None
            raise

    @property
    def egm_stop(self) -> Optional[str]:
        """Why EGM lending stopped for good on this rank, or None."""
        return self._egm_stop

    def stop_lending(self, reason: str) -> None:
        """Stop EGM lending on this rank for good; what it already lent stays."""
        if self._egm_stop is None:
            self._egm_stop = reason

    def lend_hbm(self) -> None:
        """Lend this rank's GPU memory (after warmup, before serving)."""
        if self.hbm_lend is not None:
            self.hbm_lend.mount(self._hostname())

    # -- measured late donation -----------------------------------------------

    def _auto_environ(self) -> Mapping[str, str]:
        environ = self._probes.environ
        return os.environ if environ is None else environ

    def _auto_registry(self) -> Optional[NodeRegistry]:
        path = self._probes.registry_path
        if not path:
            return None
        return NodeRegistry(path, self._auto_environ().get("SLURM_JOB_ID") or "nojob")

    def _auto_weight(self) -> float:
        """GPUs this donor stands for: its worker's GPUs on the node, split over
        the ranks that own a NUMA node."""
        return self.local_size * len(self.shares) / len(self.numa_nodes)

    def _auto_put(self) -> Dict[str, Dict[str, Any]]:
        """Record this donor's GPUs and lent bytes in the registry. Call with the node lock held."""
        registry = self._auto_registry()
        if registry is None:
            raise RuntimeError(f"{LOG_TAG}: no node registry")
        unit = {
            "weight": self._auto_weight(),
            "lent": self._auto_lent,
            "rank": self.rank,
            "cgroup": cgroup_identity(self._job_memory().get("path")),
            # Read by every measured donor of the job on the node, whatever its
            # server: their shared cgroup reading misses this memory too.
            "egm_uncharged": self._egm_held_stop,
            # Samples refresh the entry only once the late delay and the wait
            # for traffic are over: other jobs keep it that much longer.
            "quiet_s": self.late_delay_seconds + self.measured.traffic_timeout_seconds,
        }
        return registry.put(self._unit_key, unit)

    def _auto_register_unit(self) -> None:
        """Record this donor in the node registry before any registration.

        Raises:
            RuntimeError: The registry cannot be used: co-located donors split the
                node and publish uncharged EGM through it, so the donor refuses to start.
        """
        registry = self._auto_registry()
        if registry is None:
            raise RuntimeError(
                f"{LOG_TAG}: late_measured needs the node registry beside a shared node lock"
            )
        try:
            with self._node_serialized():
                units = self._auto_put()
                # A stop the job already published holds before the connector
                # budgets its segment, not only at the allocation. No second
                # registry read: one that failed would leave this entry counted.
                if self.egm and (
                    self._uncharged_marked()
                    or _stop_pending(registry)
                    or any(unit.get("egm_uncharged") is True for unit in units.values())
                ):
                    self.stop_lending("egm_uncharged")
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(
                f"{LOG_TAG}: late_measured cannot use the node registry {registry.path}: {error}"
            ) from error

    def _auto_unregister(self) -> None:
        registry = self._auto_registry()
        if registry is None:
            return
        try:
            # Runs at close, after the stop is set: wait for the lock on an
            # event of its own, bounded by the holder timeout in `_acquire`.
            with node_lock(self._node_lock_path, threading.Event()):
                if self._egm_held_stop:
                    self._auto_put()  # its EGM memory stays until exit: so does the stop
                else:
                    registry.remove(self._unit_key)
        except (OSError, RuntimeError, ValueError, _Stopped) as error:
            logger.warning(f"{LOG_TAG}_AUTO: cannot leave the node registry: {error}")
            if not self._egm_held_stop:  # the entry then expires like an abandoned one
                registry._release(self._unit_key)

    def _auto_seconds_left(self, now: float) -> Tuple[float, str]:
        if self._auto_job_end is None:
            self._auto_job_end = job_end_epoch(self._auto_environ(), self._probes.scontrol)
        end, source = self._auto_job_end
        if end is None:
            return float(self.measured.horizon_seconds), "horizon"
        return max(0.0, end - now), source

    def _publish_uncharged(self, required: bool = False) -> None:
        """Publish this donor's EGM stop to the job's other measured donors on the
        node through the registry (node lock held). Raises RuntimeError when
        ``required`` and the registry cannot be written."""
        if self.measured is None:
            return
        try:
            self._auto_put()
        except (OSError, RuntimeError, ValueError) as error:
            if required:
                raise RuntimeError(
                    f"{LOG_TAG}: cannot publish an uncharged EGM segment to the node registry: "
                    f"{error}"
                ) from error
            logger.error(f"{LOG_TAG}_AUTO_FAILED registry rank={self.rank}: {error}")

    def _publish_fixed_uncharged(self, cgroup_path: Optional[str]) -> None:
        """Publish a fixed-size or AUTO donor's uncharged segment to the job's measured
        donors on the node, whose cgroup reading misses it (node lock held).
        Weight 0: it moves no budget, it only stops their lending."""
        registry = self._auto_registry()
        if registry is None:
            return
        unit = {"weight": 0, "lent": 0, "rank": self.rank, "egm_uncharged": True, "quiet_s": 0}
        first = self._fixed_unpublished is None
        self._fixed_unpublished = (cgroup_path,)  # set first: it keeps the pending-stop file
        try:
            registry.put(self._unit_key, {**unit, "cgroup": cgroup_identity(cgroup_path)})
            self._fixed_unpublished = None
            self._release_pending_stop()  # the registry entry holds the peers from now on
        except (OSError, RuntimeError, ValueError) as error:
            if first:
                logger.error(f"{LOG_TAG}_AUTO_FAILED registry rank={self.rank}: {error}")
                # Retried until it lands: the memory stays until the process exits.
                with contextlib.suppress(RuntimeError):  # no thread: never fails the lend
                    threading.Thread(target=self._retry_fixed_uncharged, daemon=True).start()

    def _hold_pending_stop(self) -> bool:
        """Before a fixed or AUTO EGM setup (node lock held): hold the job's
        pending-stop file, so that the job's measured donors hold until the
        segment proves charged or its stop lands in the registry, even if the
        first registry write fails. False when it cannot be held."""
        import fcntl

        registry = self._auto_registry()
        if self.measured is not None or registry is None:
            return True
        path = _pending_stop_path(registry)
        with NodeRegistry._held_lock:  # a forked child closes what `_held` lists
            if path in NodeRegistry._held:
                return True
            try:
                flags = os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
                fd = os.open(path, flags, 0o644)
            except OSError:
                return False
            try:
                if os.fstat(fd).st_uid != os.getuid():  # its owner could remove it
                    raise PermissionError(path)
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError:
                os.close(fd)
                return False
            NodeRegistry._held[path] = fd
        self._pending_path = path
        return True

    def _release_pending_stop(self) -> None:
        """Release the pending-stop file, unless a stop of this donor is not in the
        registry yet or its memory stays uncharged, unmeasured or after a failed setup."""
        path = self._pending_path
        if path is None or self._fixed_unpublished is not None or self._egm_held_stop:
            return
        with NodeRegistry._held_lock:
            fd = NodeRegistry._held.pop(path, None)
            if fd is not None:
                os.close(fd)
        self._pending_path = None
        _stop_pending(self._auto_registry())  # removes the file once no donor holds it

    def _retry_fixed_uncharged(self) -> None:
        while self._fixed_unpublished is not None:
            time.sleep(FIXED_PUBLISH_RETRY_S)
            with contextlib.suppress(OSError, RuntimeError, _Stopped):
                with node_lock(self._node_lock_path, threading.Event()):
                    pending = self._fixed_unpublished
                    if pending is not None:
                        self._publish_fixed_uncharged(*pending)

    def _uncharged_seen(self) -> bool:
        """Whether a donor of this job on the node left an uncharged EGM
        segment: this server's marker, a held pending-stop file, or a registry
        entry. Call with the node lock held."""
        if self._uncharged_marked():
            return True
        registry = self._auto_registry()
        if registry is not None and _stop_pending(registry):
            return True
        return registry is not None and any(
            unit.get("egm_uncharged") is True for unit in registry.units().values()
        )

    def _auto_node(self) -> Dict[str, Any]:
        """The budget inputs of this node now. Call with the node lock held."""
        probes = self._probes
        registry = self._auto_registry()
        units = registry.units() if registry is not None else {}
        if registry is not None and self._unit_key not in units:
            units = self._auto_put()
        meminfo = _read_meminfo(probes.meminfo_path)
        job = self._job_memory()
        node_used = node_used_nonfile(probes.meminfo_path)
        out: Dict[str, Any] = {
            "active_gpus": sum(float(u.get("weight", 0)) for u in units.values()),
            "donors_on_node": len(units),
            "lent_node": sum(int(u.get("lent", 0)) for u in units.values()),
            "memtotal": meminfo.get("MemTotal"),
            "node_gpus": node_gpu_count(probes.gpu_proc_dir, probes.dev_dir),
            "cgroup_limit": job.get("limit"),
            "cgroup_path": job.get("path"),
            # Who lent `lent_node`: a reading after a donor leaves or joins
            # subtracts other lends, so it forms no slope with earlier ones.
            "registry_members": sorted(units),
        }
        if job.get("limit") is None:
            out["usage"], out["usage_source"] = node_used, "node_meminfo_nonfile"
            return out
        out["usage"], out["usage_source"] = job.get("nonfile"), "job_cgroup_nonfile"
        # A cgroup counts only what it holds. A donor of another cgroup on this
        # node (another job step's container), or of an unknown one, holds
        # memory this cgroup misses, while ``lent_node`` counts its lends. The
        # node's usage then sees them all; without it nothing is lent.
        own = cgroup_identity(job.get("path"))
        foreign = sum(
            1
            for key, unit in units.items()
            if key != self._unit_key and (own is None or unit.get("cgroup") != own)
        )
        out["foreign_cgroup_donors"] = foreign
        if foreign and out["usage"] is not None:
            if node_used is None:
                out["usage"], out["usage_source"] = None, "unknown_colocated_node_usage"
            elif node_used > out["usage"]:
                out["usage"], out["usage_source"] = node_used, "node_meminfo_nonfile_colocated"
        return out

    def _auto_sample(self) -> None:
        with self._node_serialized():
            node = self._auto_node()
            # Refresh this donor's entry, so other jobs sharing the registry
            # never take it for one a finished job left.
            if self._auto_registry() is not None:
                with contextlib.suppress(OSError, RuntimeError, ValueError):
                    self._auto_put()
        if node["usage"] is None:
            return
        now = self._probes.clock()
        # Readings of another scope (node or a cgroup) do not form one slope.
        scope = self._usage_scope(node)
        if scope != self._auto_sample_scope:
            self._auto_samples.clear()
            self._auto_sample_scope = scope
        self._auto_samples.append((now, node["usage"] - node["lent_node"]))
        while (
            self._auto_samples
            and self._auto_samples[0][0] < now - self.measured.slope_window_seconds
        ):
            self._auto_samples.popleft()

    @staticmethod
    def _usage_scope(node: Mapping[str, Any]) -> tuple:
        """What a usage reading measures: samples of different scopes form no slope."""
        return (
            node.get("usage_source"),
            node.get("cgroup_path"),
            node.get("foreign_cgroup_donors", 0) > 0,
            tuple(node.get("registry_members", ())),
        )

    def _auto_pass(self) -> Dict[str, Any]:
        """One lending pass: measure, decide, lend and log. Returns the logged record."""
        m = self.measured
        now = self._probes.clock()
        if self._auto_head is None:
            self._auto_head = self._head_role(self.master, m.head_hosts)
        head, basis = self._auto_head
        buffer_per_gpu = m.head_buffer_per_gpu if head else m.buffer_per_gpu
        seconds_left, end_source = self._auto_seconds_left(now)
        slope = growth_slope(
            list(self._auto_samples), now, m.slope_window_seconds, m.min_slope_span_seconds
        )
        first = self._auto_passes == 0
        record: Dict[str, Any] = {
            "pass": self._auto_passes,
            "rank": self.rank,
            "host": socket.gethostname(),
            "head": head,
            "head_basis": basis,
            "seconds_left": round(seconds_left, 1),
            "end_source": end_source,
            "slope_gib_per_min": None if slope is None else round(slope * 60 / _GIB, 4),
            "weight": self._auto_weight(),
        }
        amount, reason = 0, "unknown"
        with self._node_serialized():
            node: Dict[str, Any] = {}
            if self._egm_stop is None and self._uncharged_seen():
                # Another rank or server of this job found a segment its cgroup
                # missed, so the usage this pass would read is too low.
                self.stop_lending("egm_uncharged")
            if self._egm_stop is not None:
                reason = self._egm_stop
            elif self._probes.registry_path is None:
                reason = "registry_unavailable"
            else:
                node = self._auto_node()
            record.update(node)
            missing = [k for k in ("memtotal", "node_gpus", "usage") if not node.get(k)]
            if node and (missing or node["active_gpus"] <= 0):
                reason = "unknown_" + "_".join(missing or ["active_gpus"])
            elif node:
                if self._usage_scope(node) != self._auto_sample_scope:
                    # The samples measure another scope than this reading.
                    slope = None
                    record["slope_gib_per_min"] = None
                active = node["active_gpus"]
                per_gpu = node["memtotal"] / node["node_gpus"]
                if node["cgroup_limit"] is not None:
                    per_gpu = min(per_gpu, node["cgroup_limit"] / active)
                if m.budget_per_gpu is not None:
                    per_gpu = min(per_gpu, m.budget_per_gpu)
                # Co-located workers can count more GPUs than the node has.
                budget = int(min(per_gpu * active, node["memtotal"]))
                buffer = int(buffer_per_gpu * active)
                amount, reason, terms = measured_lend(
                    node_budget=budget,
                    node_buffer=buffer,
                    usage=node["usage"],
                    lent_node=node["lent_node"],
                    lent_unit=self._auto_lent,
                    weight=self._auto_weight(),
                    active_gpus=active,
                    max_lent_per_node=m.max_lent_per_node,
                    slope=slope,
                    seconds_left=seconds_left,
                    require_slope=m.first_lend_needs_slope or not first,
                    granularity=len(self.shares) * m.granularity,
                    min_segment=m.min_segment,
                )
                record.update(terms, budget=budget, buffer=buffer)
                if reason == "buffer_short" and not self._auto_short_logged:
                    logger.warning(
                        f"{LOG_TAG}_AUTO_BUFFER_SHORT rank={self.rank}: the node is "
                        f"{-terms['node_room']} bytes short of its {buffer}-byte buffer with "
                        f"{node['lent_node']} bytes lent; lending holds until the room is back"
                    )
                self._auto_short_logged = reason == "buffer_short"
                if amount > 0 and self.egm:
                    # An EGM segment can turn out uncharged, which the job's
                    # other servers learn only through the registry: lend only
                    # while it takes writes.
                    try:
                        self._auto_put()
                    except (OSError, RuntimeError, ValueError) as error:
                        amount, reason = 0, "registry_unwritable"
                        logger.error(f"{LOG_TAG}_AUTO_FAILED registry rank={self.rank}: {error}")
                if amount > 0:
                    amount, segments = self._auto_lend_locked(amount)
                    record["segments"] = segments
                    record["lend_failed"] = any(
                        seg.get("failures") or seg.get("short") for seg in segments
                    )
                    if amount == 0:
                        reason = self._egm_stop or "lend_failed"
        self._auto_passes += 1
        if first and not m.first_lend_needs_slope:
            # The slope is fit over serving from here on, not over warmup.
            self._auto_samples.clear()
        record.update(reason=reason, amount=amount, lent_unit=self._auto_lent)
        tag = "AUTO_LEND" if amount > 0 else "AUTO_HOLD"
        logger.info(f"{LOG_TAG}_{tag} {json.dumps(record, sort_keys=True, default=str)}")
        return record

    def _auto_lend_locked(self, amount: int) -> Tuple[int, List[Dict[str, Any]]]:
        """Lend ``amount`` over the owned NUMA nodes, each cut to what it can
        back. Returns the bytes lent and the segments. Call with the node lock held."""
        m = self.measured
        each = amount // len(self.shares) // m.granularity * m.granularity
        segments: List[Dict[str, Any]] = []
        lent = 0
        for share in self.shares:
            node = share.numa_node
            if self.egm:
                # An SSD-tier owner's staging comes out of the decided amount,
                # so the job grows by the amount, not by amount and staging.
                if self.ssd_tier is not None:
                    size = (each - ssd_staging_bytes()) // m.granularity * m.granularity
                else:
                    size = each
                if size < max(m.min_segment, m.granularity):
                    segments.append({"numa_node": node, "bytes": 0, "below_min": size})
                    continue
                lent += self._auto_lend_egm_locked(node, size, segments)
                continue
            base = self._late_base(node)
            # A segment that needs its own client also brings that client's
            # transfer buffer: both come out of the decided amount.
            size = each if base is not None else each - self.local_buffer_size
            obtainable = node_obtainable_bytes(self._meminfo(node))
            if obtainable is None:  # a node budget is no room on this socket: retried
                unreadable = {"numa_node": node, "error": "NUMA memory unreadable"}
                segments.append({"numa_node": node, "bytes": 0, "failures": [unreadable]})
                continue
            spare = obtainable - NODE_HEADROOM_BYTES
            size = min(size, spare if base is not None else spare - self.local_buffer_size)
            size = max(0, size) // m.granularity * m.granularity
            if size < m.granularity:
                segments.append({"numa_node": node, "bytes": 0, "obtainable": obtainable})
                continue
            reg = _Registration(f"late_auto{self._auto_passes}", DonorShare(node, 0, size), size)
            segment: Dict[str, Any] = {"numa_node": node}
            self._measured_lending = True
            try:
                if base is not None:
                    self._mount_on_locked(base, reg)
                else:
                    self._open_client_locked(reg)
            except _NoRoom as error:  # refused at the final check: recorded, retried
                segment["failures"] = [{"numa_node": node, "error": str(error)}]
            finally:
                self._measured_lending = False
                registered = reg in self._registrations
                if registered:
                    self._auto_lent += reg.bytes
                    lent += reg.bytes
                    self._auto_put()
            segments.append({**segment, "bytes": reg.bytes if registered else 0})
        return lent, segments

    def _auto_lend_egm_locked(self, node: int, size: int, segments: List[Dict[str, Any]]) -> int:
        """Lend ``size`` bytes of EGM homed on ``node``. Appends the segments and
        returns the bytes lent. Call with the node lock held."""
        lent = [0]

        def count(nbytes: int) -> None:
            # Counted as each segment registers, so that co-located donors
            # see it even if a later step of this lend raises.
            lent[0] += nbytes
            self._auto_lent += nbytes
            self._auto_put()

        self._measured_lending = True
        try:
            summary = self._lend_egm_locked(
                f"late_auto{self._auto_passes}", node, size, on_lent=count
            )
        finally:
            self._measured_lending = False
        segments.extend(summary["segments"])
        if summary["lent"] < summary["planned"]:
            short = summary["planned"] - summary["lent"]
            failures = list(summary["refused"])
            if summary["failed"] is not None:
                failures.append(summary["failed"])
            segments.append({"numa_node": node, "bytes": 0, "short": short, "failures": failures})
        return lent[0]

    def _auto_next_delay(self, failed: bool, record: Optional[Mapping[str, Any]] = None) -> float:
        """Seconds to the next pass: after a failed or short lend, up to
        ``lend_retries`` quick passes with doubling delays; after a growth-guard
        hold with nothing lent, up to ``guard_resamples`` quick full passes; then
        the normal cadence, and the count starts again."""
        m = self.measured
        if failed:
            self._auto_resamples = 0
            if self._auto_retries >= m.lend_retries:
                # The quick passes start again after this normal-cadence one.
                self._auto_retries = 0
                return m.topup_seconds
            delay = min(m.topup_seconds, m.lend_retry_seconds * (2**self._auto_retries))
            self._auto_retries += 1
            return delay
        self._auto_retries = 0
        held = record is not None and record.get("reason") == "growth_guard"
        if not held or self._auto_lent > 0 or self._auto_resamples >= m.guard_resamples:
            self._auto_resamples = 0
            return m.topup_seconds
        self._auto_resamples += 1
        delay = min(m.topup_seconds, m.guard_resample_seconds)
        logger.info(
            f"{LOG_TAG}_AUTO_RESAMPLE rank={self.rank} resample={self._auto_resamples}/"
            f"{m.guard_resamples} in {delay:g} s"
        )
        return delay

    def _auto_wait_traffic(self) -> bool:
        """Wait for the first request when the executor asks. False when closing."""
        if not self.wait_traffic or self.traffic_probe is None:
            return True
        started = self._probes.clock()
        while not self.traffic_probe():
            if self._probes.clock() - started >= self.measured.traffic_timeout_seconds:
                logger.warning(f"{LOG_TAG}_AUTO: no request arrived; lending anyway")
                return True
            if self._stop.wait(TRAFFIC_POLL_S):
                return False
        return True

    def _auto_loop(self) -> None:
        m = self.measured
        try:
            if self._stop.wait(self.late_delay_seconds) or not self._auto_wait_traffic():
                return
            clock = self._probes.clock
            next_pass = next_sample = clock()
            while not self._stop.is_set():
                now = clock()
                if now >= next_pass:
                    record: Optional[Dict[str, Any]] = None
                    try:
                        record = self._auto_pass()
                        failed = bool(record.get("lend_failed"))
                    except _Stopped:
                        return
                    except Exception as error:  # noqa: BLE001 - this pass holds; the next one retries
                        self._auto_passes += 1
                        failed = True
                        logger.error(f"{LOG_TAG}_AUTO_FAILED pass rank={self.rank}: {error}")
                    next_pass = now + self._auto_next_delay(failed, record)
                    next_sample = clock()
                if now >= next_sample:
                    try:
                        self._auto_sample()
                    except _Stopped:
                        return
                    except Exception as error:  # noqa: BLE001 - one sample lost
                        logger.warning(f"{LOG_TAG}_AUTO sample failed rank={self.rank}: {error}")
                    next_sample = now + m.sample_seconds
                if self._stop.wait(max(0.0, min(next_pass, next_sample) - clock())):
                    return
        except _Stopped:
            return
        except BaseException as error:  # noqa: BLE001 - nobody to raise to
            self._late_error = error
            logger.error(f"{LOG_TAG}_FAILED phase=late_auto rank={self.rank}: {error}")

    def _auto_start(self) -> None:
        """Start the measured lending thread once, on the owners of a NUMA share only."""
        with self._lock:
            if self._auto_started or not self.shares or self._stop.is_set():
                return
            self._auto_started = True
            self._late_thread = threading.Thread(
                target=self._auto_loop, name="store-host-donor-late-auto", daemon=True
            )
            self._late_thread.start()
        params = {k: v for k, v in self.measured.__dict__.items() if k != "head_hosts"}
        record = {"rank": self.rank, "weight": self._auto_weight(), "params": params}
        logger.info(f"{LOG_TAG}_AUTO_START {json.dumps(record, sort_keys=True)}")

    # -- shutdown -------------------------------------------------------------

    def close(self) -> bool:
        """Release every registration, mounted segments before their client. Idempotent.

        Returns False when some memory could not be released; it then stays
        registered and allocated until the process exits.
        """
        self.retire_requested = True
        with self._close_lock:
            released = self._close_locked()
        if released:
            self._release_permit()
        return released

    def _close_locked(self) -> bool:
        if self._closed:
            return True
        self._stop.set()
        # The GPU lend shares no state with the registration threads, so it
        # is released first, even if one of them cannot be joined.
        lend_ok = self.hbm_lend.close() if self.hbm_lend is not None else True
        # The late thread is joined first.
        for name in ("_late_thread", "_startup_thread"):
            with self._lock:
                thread = getattr(self, name)
            # An unstarted thread (a close racing its launch) never registers:
            # it checks the stop flag first.
            if (
                thread is not None
                and thread.ident is not None
                and thread is not threading.current_thread()
            ):
                thread.join(JOIN_TIMEOUT_S)
                if thread.is_alive():
                    logger.error(
                        f"{LOG_TAG}: registration thread still running at close; "
                        "memory retained until process exit"
                    )
                    return False
        with self._lock:
            pending = list(self._registrations)
        ok = lend_ok
        # Segments mounted on another registration's client go first; a client
        # is closed only once nothing mounted on it is left.
        for reg in sorted(pending, key=lambda r: r.own_client):
            if reg.own_client:
                with self._lock:
                    children = [
                        c for c in self._registrations if not c.own_client and c.store is reg.store
                    ]
                if children:
                    logger.error(
                        f"{LOG_TAG}: keeping the NUMA node {reg.share.numa_node} client "
                        f"open: {len(children)} segment(s) mounted on it were not "
                        "released; memory retained until process exit"
                    )
                    ok = False
                    continue
            ok = self._retire(reg) and ok
        self._closed = ok
        if ok and self.measured is not None:
            self._auto_unregister()
        return ok

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            regs = list(self._registrations)
        return {
            "rank": self.rank,
            "local_rank": self.local_rank,
            "shares": [share.__dict__ for share in self.shares],
            "registered_bytes": sum(r.bytes for r in regs),
            "registrations": [(r.phase, r.share.numa_node, r.bytes) for r in regs],
        }


# --------------------------------------------------------------------------
# Process-wide instance
# --------------------------------------------------------------------------

_ACTIVE: Any = None
_ACTIVE_LOCK = threading.Lock()
# Holds the slot while one caller builds its donor, so a concurrent start fails
# instead of creating a second donor that cleanup cannot reach.
_RESERVED = object()


def active_donor() -> Optional[StoreHostDonor]:
    donor = _ACTIVE
    return None if donor is _RESERVED else donor


def egm_lending_stopped() -> bool:
    """Whether the active donor stopped lending EGM for good, so it adopts nothing.

    A measured donor first takes up a stop the job published since it started.
    """
    donor = active_donor()
    if donor is None:
        return False
    if donor.measured is not None and donor.egm and donor.egm_stop is None:
        try:
            with donor._node_serialized():
                if donor._uncharged_seen():
                    donor.stop_lending("egm_uncharged")
        except Exception as error:  # noqa: BLE001 - every rank must reach the budget exchange
            # An unreadable registry stops this rank's lending; the stop is its
            # own, never published to the job's other donors.
            logger.error(f"{LOG_TAG}_AUTO_FAILED registry rank={donor.rank}: {error}")
            donor.stop_lending("egm_registry_unreadable")
    return donor.egm_stop is not None


def check_store_pool(master: str, metadata_server: str) -> None:
    """Raise unless an active NVLink donor serves the KV connector's pool.

    Checked whatever the connector's segment size: one that contributes no
    segment still reads and writes the pool the donor lends to.
    """
    donor = active_donor()
    if donor is not None and donor.egm:
        donor.check_store_pool(master, metadata_server)


def adopt_store_segment(
    size: int, master: str, metadata_server: str, hostname: Optional[str] = None
) -> int:
    """Have this process's donor provide the KV connector's segment over EGM.

    ``master`` and ``metadata_server`` name the connector's pool. Returns the
    bytes provided. A connector on an NVLink pool calls this in place of
    mounting the segment itself.
    """
    donor = active_donor()
    if donor is None:
        raise RuntimeError(
            f"{EGM_TAG}: an {EGM_PROTOCOL} pool moves the KV connector's {size}-byte segment "
            "to the store host donor, but this server runs none; set store_host_donor "
            f"with protocol {EGM_PROTOCOL!r} and leave {DISABLE_ENV} unset"
        )
    return donor.adopt_store_segment(size, master, metadata_server, hostname)


def close_active_donor(expected: Optional["StoreHostDonor"] = None) -> bool:
    """Release the process's donor, if any. Safe to call more than once.

    With ``expected``, release only that donor: one already replaced as the
    active donor (retired, then another started) is closed on its own, which
    is a no-op once closed, and the newer donor is left alone.
    """
    global _ACTIVE
    with _ACTIVE_LOCK:
        donor = _ACTIVE
    if expected is not None and donor is not expected:
        return expected.close()
    if donor is None or donor is _RESERVED:
        return True
    ok = donor.close()
    if ok:
        with _ACTIVE_LOCK:
            if _ACTIVE is donor:
                _ACTIVE = None
    return ok


def _reserve_active_slot() -> None:
    """Hold the process slot for a new donor.

    A donor its owner retired but could not fully release still holds the
    slot, possibly after that owner dropped its last reference to it (an
    outer shutdown that finished anyway). Retry its release here before
    refusing; a donor no owner has retired is never closed.
    """
    global _ACTIVE
    with _ACTIVE_LOCK:
        stale = _ACTIVE
    if isinstance(stale, StoreHostDonor) and stale.retire_requested:
        logger.warning(f"{LOG_TAG}: retrying the release of a retired donor before a new start")
        close_active_donor(stale)
    with _ACTIVE_LOCK:
        if _ACTIVE is not None:
            retired = isinstance(_ACTIVE, StoreHostDonor) and _ACTIVE.retire_requested
            raise RuntimeError(
                f"{LOG_TAG}: a donor is already active in this process"
                + ("; it was retired but its memory still cannot be released" if retired else "")
            )
        _ACTIVE = _RESERVED


def _late_auto_from_config(config: Any, environ: Mapping[str, str]) -> LateAuto:
    auto = LateAuto(
        host_budget_per_gpu=_parse(config.host_budget_per_gpu),
        store_per_gpu=_parse(config.store_per_gpu),
        process_peak_per_gpu=_parse(config.process_peak_per_gpu),
        head_process_peak_per_gpu=_parse(config.head_process_peak_per_gpu),
        margin_per_gpu=_parse(config.margin_per_gpu),
        granularity=_parse(config.granularity),
        head_hosts=tuple(config.head_hosts) if config.head_hosts else None,
        job_memory_limit=(
            None if config.job_memory_limit is None else _parse(config.job_memory_limit)
        ),
    )
    path = environ.get(CONFIG_PATH_ENV)
    if path:
        try:
            with open(path) as handle:
                document = json.load(handle)
        except (OSError, ValueError):
            document = None
        if not isinstance(document, dict):
            logger.warning(f"{LOG_TAG}: ignoring {CONFIG_PATH_ENV}={path}: not a JSON object")
            document = {}
        segment = document.get("global_segment_size")
        if segment is not None and _parse(segment) != auto.store_per_gpu:
            raise ValueError(
                f"{LOG_TAG}: late_auto.store_per_gpu={auto.store_per_gpu} bytes but "
                f"{path} sets global_segment_size={segment}; the budget would not hold"
            )
    return auto


def start_store_host_donor(
    config: Optional["StoreHostDonorConfig"],
    *,
    rank: int,
    local_rank: int,
    local_size: int,
    environ: Optional[Mapping[str, str]] = None,
    numa_nodes: Optional[Sequence[int]] = None,
    connector_protocol: Optional[str] = None,
    **donor_kwargs,
) -> Optional[StoreHostDonor]:
    """Create this process's donor from ``llm_args.store_host_donor`` and start
    its startup registrations. Returns None when the feature is off.

    ``connector_protocol`` is the protocol this server's KV connector will
    use, when the server runs one; a donor on another protocol is refused
    before it registers anything.

    Every rank gets a donor when the config is set, including ranks that own
    no share, so the collective steps around the late phase stay uniform.
    """
    global _ACTIVE
    environ = os.environ if environ is None else environ
    if config is None:
        return None
    if environ.get(DISABLE_ENV, "0") == "1":
        logger.warning(f"{LOG_TAG}: {DISABLE_ENV}=1, store_host_donor ignored")
        return None
    auto = config.late_auto if config.late_size_per_node == "auto" else None
    if "node_lock" not in donor_kwargs:
        if auto is not None and auto.job_memory_limit is not None:
            require_shared_node_lock("store_host_donor.late_auto.job_memory_limit", environ)
        if config.late_size_per_node == "auto" and getattr(config, "late_measured", None):
            # Co-located donors split one node budget through the registry
            # beside the lock, so they must all open the same one.
            require_shared_node_lock("store_host_donor.late_measured", environ)
        # The lock comes from the same environment the check above read.
        lock_path, named = node_lock_path(environ)
        if named:
            donor_kwargs["node_lock"] = lock_path
    if (
        connector_protocol is not None
        and connector_protocol != config.protocol
        and EGM_PROTOCOL in (connector_protocol, config.protocol)
    ):
        # The connector would refuse the pair only after the model loaded,
        # while the donor's segments were already in the pool.
        raise ValueError(
            f"{LOG_TAG}: store_host_donor.protocol is {config.protocol!r} but this "
            f"server's KV connector uses {connector_protocol!r}; set "
            f"protocol {EGM_PROTOCOL!r} in both or in neither"
        )
    _reserve_active_slot()
    try:
        donor = _build_donor(
            config, rank, local_rank, local_size, environ, numa_nodes, donor_kwargs
        )
    except BaseException:
        with _ACTIVE_LOCK:
            if _ACTIVE is _RESERVED:
                _ACTIVE = None
        raise
    with _ACTIVE_LOCK:
        _ACTIVE = donor
    try:
        # Both fail here, before model load, rather than after warmup.
        donor.check_job_bound()
        donor.check_bindable()
        donor.start_startup()
        with _ACTIVE_LOCK:
            if _ACTIVE is not donor:
                raise RuntimeError(f"{LOG_TAG}: the donor was closed while it started")
    except BaseException:
        # Nothing was registered yet; an unstarted donor must not hold the slot,
        # or every later start and close_active_donor() would fail on it.
        with _ACTIVE_LOCK:
            if _ACTIVE is donor:
                _ACTIVE = None
        raise
    return donor


def _late_sizing(config: Any, environ: Mapping[str, str]) -> tuple:
    """(late_auto, measured, fixed late bytes per node) of a config.

    ``auto`` sizes the late portion from the ``late_auto`` budget or from
    measured memory (``late_measured``); anything else is a fixed size per node.
    """
    measured = getattr(config, "late_measured", None)
    if config.late_size_per_node != "auto":
        return None, None, _parse(config.late_size_per_node)
    if measured is not None and config.late_auto is None:
        optional = (measured.budget_per_gpu, measured.max_lent_per_node)
        budget, max_lent = (None if v is None else _parse(v) for v in optional)
        return (
            None,
            MeasuredAuto(
                buffer_per_gpu=_parse(measured.buffer_per_gpu),
                head_buffer_per_gpu=_parse(measured.head_buffer_per_gpu),
                budget_per_gpu=budget,
                max_lent_per_node=max_lent,
                head_hosts=tuple(measured.head_hosts) if measured.head_hosts else None,
            ),
            0,
        )
    if config.late_auto is None or measured is not None:
        raise ValueError(
            f"{LOG_TAG}: late_size_per_node 'auto' needs exactly one of late_auto and late_measured"
        )
    return _late_auto_from_config(config.late_auto, environ), None, 0


def _build_donor(
    config: "StoreHostDonorConfig",
    rank: int,
    local_rank: int,
    local_size: int,
    environ: Mapping[str, str],
    numa_nodes: Optional[Sequence[int]],
    donor_kwargs: Dict[str, Any],
) -> StoreHostDonor:
    """Plan, construct and log one donor (the caller holds the process slot)."""
    nodes = (
        list(config.numa_nodes)
        if config.numa_nodes
        else (list(numa_nodes) if numa_nodes is not None else cpu_numa_nodes())
    )
    startup = _parse(config.startup_size_per_node)
    auto, measured, late = _late_sizing(config, environ)
    shares = plan_shares(startup, late, nodes, local_rank, local_size)
    pool = resolve_pool_settings(config.master, environ, timeout=config.master_timeout)
    master = pool.master
    egm = config.protocol == EGM_PROTOCOL
    # What the pool's own source declared, then what the other sources that
    # reach the same master declare. A donor without a KV connector has no
    # other check against a pool whose other members speak another protocol,
    # and it registers before any connector could check.
    declared = list(pool.declared_protocols)
    declared += [d for d in pool_declarations(config.master, environ, master) if d not in declared]
    conflicting = [(p, where) for p, where in declared if p != config.protocol]
    if conflicting and (egm or any(p == EGM_PROTOCOL for p, _ in conflicting)):
        protocol, where = conflicting[0]
        raise ValueError(
            f"{LOG_TAG}: {where} declares protocol {protocol!r} for the pool at "
            f"{master}, but store_host_donor.protocol is {config.protocol!r}; declare "
            f"one protocol for the pool (a master publishes it with --protocol), or "
            "remove the declaration"
        )
    if egm:
        # Every client speaks nvlink over EGM; the pool names it or nothing.
        donor_kwargs = {"egm": True, **donor_kwargs}
    elif pool.protocol != config.protocol:
        raise ValueError(
            f"{LOG_TAG}: the pool from {pool.source} uses protocol {pool.protocol!r}; a "
            "donation needs an rdma pool (a tcp segment is committed only when the pool "
            "writes it, so no room check can hold)"
        )
    if getattr(config, "ssd_tier", None) is not None:
        tier = config.ssd_tier
        donor_kwargs = {
            "ssd_tier": SsdTier(
                root=tier.root,
                node_capacity=_parse(tier.node_capacity),
                dram_per_node=_parse(tier.dram_per_node),
            ),
            **donor_kwargs,
        }
    hbm = _parse(config.hbm_lend_size_per_gpu)
    device_name = ""
    if (shares or hbm) and not egm:
        from .connectors.mooncake_store.master import resolve_donor_devices

        device_name = resolve_donor_devices(
            config.device_name, "store_host_donor.device_name", environ
        )
    if hbm > 0:
        factory = donor_kwargs.get("store_factory", _default_store_factory)
        if egm and factory is _default_store_factory:
            # mooncake.store reads MOONCAKE_STORE_BACKEND on import, which the
            # latch sets; the donor latches again, which then changes nothing.
            latch_egm_environment()
        # Refused here, before the model loads, rather than after warmup.
        hbm_lend_binding_check(
            _store_type(factory),
            EGM_PROTOCOL if egm else config.protocol,
            bridge=config.hbm_lend_bridge_path is not None,
            bridge_path=config.hbm_lend_bridge_path,
        )
        if not egm:
            from .connectors.mooncake_store.gpudirect import select_registration_path

            # The lend registers a CUDA buffer over RDMA: fix the registration
            # path (dma-buf where needed) before this process's first client.
            select_registration_path(config.protocol, registers_device_memory=True)
        donor_kwargs = {
            "hbm_lend": StoreHbmLend(
                size=hbm,
                master=master,
                protocol=EGM_PROTOCOL if egm else config.protocol,
                device_name=device_name,
                metadata_server=pool.metadata_server,
                rank=rank,
                store_factory=donor_kwargs.get("store_factory", _default_store_factory),
                bridge_path=config.hbm_lend_bridge_path,
            ),
            **donor_kwargs,
        }
    donor = StoreHostDonor(
        master=master,
        metadata_server=pool.metadata_server,
        shares=shares,
        rank=rank,
        local_rank=local_rank,
        local_size=local_size,
        protocol=config.protocol,
        device_name=device_name,
        local_buffer_size=_parse(config.local_buffer_size),
        local_hostname=config.local_hostname,
        late_mode=config.late_mode,
        late_delay_seconds=config.late_delay_seconds,
        late_auto=auto,
        measured=measured,
        startup_per_node=startup,
        numa_nodes=nodes,
        **donor_kwargs,
    )
    plan = {
        "rank": rank,
        "local_rank": local_rank,
        "local_size": local_size,
        "numa_nodes": nodes,
        "startup_per_node": startup,
        "late_per_node": "measured" if measured else ("auto" if auto is not None else late),
        "late_auto": None
        if auto is None
        else {k: v for k, v in auto.__dict__.items() if k != "head_hosts"}
        | {"head_hosts": list(auto.head_hosts) if auto.head_hosts else None},
        "owned": [share.__dict__ for share in shares],
        "master": master,
        "metadata_server": pool.metadata_server,
        "pool_source": pool.source,
        "late_mode": config.late_mode,
        "late_delay_seconds": config.late_delay_seconds,
        "hbm_lend_per_gpu": hbm,
    }
    if egm:
        plan.update(memory="egm", protocol=EGM_PROTOCOL, late_mode=donor.late_mode)
    logger.info(f"{LOG_TAG}_PLAN {json.dumps(plan, sort_keys=True)}")
    return donor


atexit.register(close_active_donor)
