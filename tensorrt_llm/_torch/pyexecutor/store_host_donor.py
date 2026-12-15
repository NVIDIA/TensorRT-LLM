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
"""Lend plain host memory to a Mooncake store pool from inside the worker.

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
shuts down. Only rdma pools are joined: a tcp segment is committed only when
the pool writes it, so no room check before registration could hold. No CUDA memory is involved and no KV cache is
registered, so a connector-free server stays connector-free, and a server
that also runs the ``mooncake-store`` connector keeps its connector client
separate.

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

Every registration logs one ``STORE_HOST_DONOR_REGISTERED`` line and every
release one ``STORE_HOST_DONOR_RETIRED`` line.
``TLLM_DISABLE_STORE_HOST_DONOR=1`` turns the feature off.

Every donor on a node takes one lock around its room check and allocation.
It lives in ``/dev/shm`` by default; donors whose containers do not share
that mount name a shared directory with ``TLLM_STORE_HOST_DONOR_LOCK_DIR``,
which a ``late_auto.job_memory_limit`` (a host-wide bound) requires.

``protocol: nvlink`` joins an NVLink pool instead (see
``connectors/mooncake_store/nvlink.py``). Every share is then a Mooncake client
of its own whose segment Mooncake allocates as EGM on the share's NUMA node:
host memory the GPUs reach over NVLink-C2C and the NVLink fabric. An EGM
segment is built from large free blocks, so a fragmented node can refuse part
of what its free memory counts. A late share is therefore lent in as many
segments as it takes: after a failed setup the next one reuses the memory the
failure kept charged to the job, the part the node cannot back moves to the
node's other NUMA nodes, page cache is pushed off the node first, and a share
that stays short is retried in the background. ``gpu_lend`` also mounts part of
each rank's GPU memory in the pool after warmup (see
``connectors/mooncake_store/gpu_lend.py``).
"""

import atexit
import contextlib
import ctypes
import errno
import json
import os
import platform
import socket
import stat
import threading
import time
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    cast,
)

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import StoreHostDonorConfig

__all__ = [
    "DISABLE_ENV",
    "MASTER_ENV",
    "DonorShare",
    "LateAuto",
    "StoreHostDonor",
    "active_donor",
    "cgroup_memory",
    "close_active_donor",
    "cpu_numa_nodes",
    "head_node_role",
    "late_auto_per_gpu",
    "node_numa_disagreement",
    "plan_shares",
    "PoolSettings",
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


class _Stopped(Exception):
    """The donor was closed while a registration waited; not a failure."""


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
    #: None when the source is a bare ``host:port``, which does not say.
    protocol: Optional[str] = None
    source: str = ""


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
    connector's bare form does, except the protocol, which the donor's own
    config then decides. A manifest is waited for up to ``timeout``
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
            return PoolSettings(
                master=manifest.master_server_address,
                metadata_server=manifest.metadata_server,
                protocol=manifest.protocol,
                source=value,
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
        return settings
    raise ValueError(
        "store_host_donor needs the Mooncake master: set store_host_donor.master, "
        f"or export {MASTER_ENV}=host:port (or {CONFIG_PATH_ENV}) for the workers."
    )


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
# EGM segments of an NVLink pool
# --------------------------------------------------------------------------

NVLINK_PROTOCOL = "nvlink"
#: Smallest physically contiguous block an EGM (HOST_NUMA) allocation is built
#: from: cuMemGetAllocationGranularity reports 2 MiB for HOST_NUMA memory.
EGM_HOST_BLOCK = 2 << 20
#: Every EGM segment is a whole number of these, so the size asked for is the
#: size mounted under any HOST_NUMA allocation granularity up to it.
EGM_ALIGN = _GIB
#: Most EGM clients one process keeps open (each is a transfer engine and a port).
EGM_MAX_CLIENTS = 16
#: A registration whose job-cgroup growth falls below this share of its size
#: is not charged as host memory; it is reported.
EGM_CHARGED_FRACTION = 0.5
#: Failed setups one late EGM lend accepts per NUMA node before it moves on.
EGM_LEND_FAILS_PER_NODE = 5
#: Free large-block memory a retried late EGM lend leaves on its NUMA node.
EGM_USABLE_MARGIN = 2 * _GIB
#: A late EGM lend that leaves more than this kept but not lent is reported.
EGM_KEPT_REPORT_BYTES = 2 * _GIB
#: After a failed EGM setup, the job cgroup and the NUMA node are read every
#: this many seconds until both hold still (the driver may still be returning
#: pages), for at most `EGM_SETTLE_SECONDS`, before the next setup.
EGM_SETTLE_INTERVAL = 0.5
EGM_SETTLE_SECONDS = 10.0
EGM_SETTLE_STILL_BYTES = 256 << 20
#: A late EGM share that stays short is retried in the background every this
#: many seconds, at most `EGM_LATE_RETRY_PASSES` times.
EGM_LATE_RETRY_SECONDS = 300.0
EGM_LATE_RETRY_PASSES = 12
#: Cgroup room a segment that reuses kept memory leaves free even if it were
#: all fresh memory.
EGM_REUSE_CGROUP_MARGIN = 2 * _GIB
#: EGM clients a reuse lend leaves unopened, so cutting kept memory into
#: segments never reaches the client cap (which stops lending for good).
EGM_REUSE_CLIENT_RESERVE = 2
#: A reuse segment the cgroup room cuts below this (or below what the plan
#: still needs) is not opened: too many small clients for too little memory.
EGM_REUSE_MIN_SEGMENT = 8 * _GIB
#: Free memory a late EGM segment leaves on its NUMA node (free plus
#: reclaimable), at least `NODE_HEADROOM_BYTES`.
EGM_NUMA_FLOOR_BYTES = 24 * _GIB
#: A page-cache reclaim smaller than this is not worth a pass over the node.
EGM_RECLAIM_MIN_BYTES = 4 * _GIB


class EgmSetupError(RuntimeError):
    """Mooncake could not set up an EGM client (its ``setup`` returned nonzero)."""


def node_egm_usable_bytes(
    node: int,
    buddyinfo_path: str = "/proc/buddyinfo",
    page_size: Optional[int] = None,
    block: int = EGM_HOST_BLOCK,
) -> Optional[int]:
    """Free memory of a NUMA node in blocks an EGM allocation can use, or None.

    An EGM allocation is built from free blocks of at least ``block`` bytes,
    so free memory split into smaller pieces (counted in MemFree) may not back
    it. This sums the node's free blocks of that order and above from the
    buddy allocator. It is a hint, not a bound: the kernel can sometimes
    assemble more blocks while the allocation runs.
    """
    if page_size is None:
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, AttributeError):
            return None
    if page_size <= 0:
        return None
    order = max(0, (max(1, block // page_size) - 1).bit_length())
    total, found = 0, False
    try:
        with open(buddyinfo_path) as handle:
            for line in handle:
                # "Node 0, zone   Normal   1180  16528 ..."
                parts = line.split()
                if len(parts) < 5 or parts[0] != "Node" or parts[1].rstrip(",") != str(node):
                    continue
                found = True
                for index, count in enumerate(parts[4:]):
                    if index >= order:
                        total += int(count) * (page_size << index)
    except (OSError, ValueError):
        return None
    return total if found else None


def touch_reclaim(
    node: int, nbytes: int, meminfo: Optional[Callable[[int], Dict[str, int]]] = None
) -> int:
    """Touch ``nbytes`` of anonymous memory on the calling thread's bound NUMA
    node, then free it: the kernel reclaims that node's page cache to back it,
    which leaves the memory free for an EGM allocation (``cuMemCreate`` on a
    host NUMA node does not reclaim page cache itself). Stops early when the
    node's free plus reclaimable memory falls below the headroom, so it cannot
    drive the node into the OOM killer. Returns the bytes touched.
    """
    import mmap

    meminfo = meminfo or node_meminfo
    block = bytes(64 << 20)
    done = 0
    region = mmap.mmap(-1, nbytes)
    try:
        while done + len(block) <= nbytes:
            region.write(block)
            done += len(block)
            if (done // len(block)) % 16 == 0:
                obtainable = node_obtainable_bytes(meminfo(node))
                if obtainable is not None and obtainable < NODE_HEADROOM_BYTES:
                    break
    finally:
        region.close()
    return done


def _current_device() -> int:
    import torch

    return torch.cuda.current_device()


def _default_gpu_lend(plan: Any, **kwargs: Any) -> Any:
    from .connectors.mooncake_store.gpu_lend import GpuLend

    return GpuLend(plan, **kwargs)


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
        startup_per_node: int = 0,
        numa_nodes: Sequence[int] = (),
        head_role: Callable[..., tuple] = head_node_role,
        job_memory: Optional[Callable[[], Dict[str, Any]]] = None,
        node_lock: Any = _DEFAULT_LOCK,
        store_factory: Callable[[], Any] = _default_store_factory,
        bind_thread: Callable[[int], None] = _bind_current_thread,
        meminfo: Callable[[int], Dict[str, int]] = node_meminfo,
        egm_usable: Callable[[int], Optional[int]] = node_egm_usable_bytes,
        egm_reclaim: Optional[Callable[[int, int], Any]] = touch_reclaim,
        gpu_lend: Optional[Any] = None,
        gpu_lend_factory: Callable[..., Any] = _default_gpu_lend,
        current_device: Callable[[], int] = _current_device,
    ) -> None:
        if late_mode not in ("auto", "same_client", "new_client"):
            raise ValueError(f"{LOG_TAG}: unknown late_mode {late_mode!r}")
        if not 0 <= late_delay_seconds <= threading.TIMEOUT_MAX:
            raise ValueError(
                f"{LOG_TAG}: late_delay_seconds must be between 0 and {threading.TIMEOUT_MAX}"
            )
        self.master = master
        self.shares = list(shares)
        self.rank = rank
        self.local_rank = local_rank
        self.local_size = local_size
        if protocol not in ("rdma", NVLINK_PROTOCOL):
            raise ValueError(
                f"{LOG_TAG}: a donation needs an rdma or nvlink pool, not {protocol!r}: a tcp "
                "segment is committed only when the pool writes it, so no room check can hold"
            )
        #: Whether every segment is EGM of an NVLink pool.
        self.egm = protocol == NVLINK_PROTOCOL
        if self.egm:
            if late_auto is not None:
                raise ValueError(f"{LOG_TAG}: an nvlink pool takes a fixed late size, not 'auto'")
            if late_mode == "same_client":
                raise ValueError(
                    f"{LOG_TAG}: an nvlink pool cannot mount a late segment on the startup "
                    "client: a segment mounted on an existing client is plain host memory "
                    "its peers cannot reach over NVLink"
                )
            # Each EGM segment is a client of its own, which transfers nothing.
            device_name, local_buffer_size, late_mode = "", 0, "new_client"
        if gpu_lend is not None and not self.egm:
            raise ValueError(f"{LOG_TAG}: gpu_lend needs an nvlink pool")
        self.protocol = protocol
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
        self._head_role = head_role
        self._job_memory = job_memory if job_memory is not None else _default_job_memory
        self._node_lock_path = "" if node_lock is _DEFAULT_LOCK else node_lock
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
        self._closed = False
        # Set once an owner asks to retire this donor; a later start may then
        # retry a release that failed (see `_reserve_active_slot`).
        self.retire_requested = False
        self._close_lock = threading.Lock()
        self._stop = threading.Event()
        self._egm_usable = egm_usable
        #: ``reclaim(node, nbytes)``: push page cache off a NUMA node (runs bound to it).
        self._egm_reclaim = egm_reclaim
        #: Why EGM lending stopped for good, or None.
        self._egm_stop: Optional[str] = None
        #: Per NUMA node: bytes this lend's failed EGM setups left charged to
        #: the job, which the driver hands to the next allocation there.
        self._egm_kept: Dict[int, int] = {}
        #: Late shares that stayed short: [phase, home node, short bytes,
        #: {node: bytes failed setups left kept}], retried in the background.
        self._egm_late_short: List[List[Any]] = []
        self._egm_late_retry_thread: Optional[threading.Thread] = None
        self.gpu_lend_plan = gpu_lend
        self._gpu_lend_factory = gpu_lend_factory
        self._current_device = current_device
        self._gpu_lend: Any = None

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
        reused: int = 0,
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

        ``reused`` is memory a failed EGM setup took from the node that this
        allocation is expected to reuse, so the node needs that much less free
        memory. It is an estimate, so the cgroup check does not count on it.
        """
        # Mooncake rounds a segment up to whole slabs, and opening a client
        # also allocates its transfer buffer under the binding.
        need = slab_rounded(size) + (self.local_buffer_size if client else 0)
        node_need = max(0, need - max(0, reused))
        kept = NODE_HEADROOM_BYTES + (self._socket_margin() + spare if auto else 0)
        info = self._meminfo(node)
        obtainable = node_obtainable_bytes(info)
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
            if bound.limited and (bound.room is None or need + reserve > bound.room):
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
            record.update(memory="egm", **egm)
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

    def _open_egm_client_locked(self, reg: _Registration, reused: int = 0) -> None:
        """Open one client whose segment Mooncake allocates as EGM on the share's
        NUMA node. Call with the node lock held.

        ``reused`` is memory an earlier failed setup on this node left charged
        to the job; the driver backs this segment from it first, so the job
        cgroup grows by that much less.

        Raises:
            EgmSetupError: When Mooncake's setup fails.
            RuntimeError: When the client cap, the node or the job refuses it.
        """
        from .connectors.mooncake_store.nvlink import egm_setup_config, note_nvlink_client

        node = reg.share.numa_node
        reg.bytes = reg.bytes // EGM_ALIGN * EGM_ALIGN
        if reg.bytes <= 0:
            return
        if self._egm_live_clients() >= EGM_MAX_CLIENTS:
            raise RuntimeError(
                f"{LOG_TAG}: {EGM_MAX_CLIENTS} EGM clients already open on rank {self.rank}"
            )
        before = self._check_headroom(node, reg.bytes, client=True, reused=reused)
        job_before = self._job_memory().get("nonfile")
        hostname = self._hostname()
        config = egm_setup_config(
            hostname=hostname,
            master=self.master,
            metadata_server=self.metadata_server,
            size=reg.bytes,
            numa_node=node,
        )
        started = time.monotonic()

        def work():
            store = self._store_factory()
            note_nvlink_client()
            status = store.setup(config)
            if status != 0:
                # A failed setup is never registered, so nothing else would
                # release what it allocated.
                with contextlib.suppress(Exception):
                    store.close()
                free = before.get("MemFree")
                raise EgmSetupError(
                    f"{LOG_TAG}: EGM setup failed with status {status} (master={self.master}, "
                    f"requested={reg.bytes}, numa_node={node}, numa_memfree="
                    f"{'unknown' if free is None else free}); an nvlink pool has no RDMA "
                    "fallback"
                )
            return store

        reg.store = self._run_bound(node, work, f"store-host-donor-{reg.phase}-n{node}")
        reg.segment_name = _segment_name(reg.store, hostname)
        with self._lock:
            self._registrations.append(reg)
        job_after = self._job_memory().get("nonfile")
        cgroup_delta = None if job_before is None or job_after is None else job_after - job_before
        # Memory the driver pooled earlier (a failed setup, a closed client)
        # was charged when it left the node; reusing it grows neither the
        # cgroup nor the node's usage. Only memory that leaves the node
        # without being charged is a shortfall.
        was = node_obtainable_bytes(before)
        now = node_obtainable_bytes(self._meminfo(node))
        node_taken = None if was is None or now is None else was - now
        egm = {"cgroup_delta": cgroup_delta, "node_taken": node_taken, "kept_reused": reused}
        self._log_registered(reg, time.monotonic() - started, before, egm=egm)
        threshold = EGM_CHARGED_FRACTION * reg.bytes
        if (
            cgroup_delta is not None
            and cgroup_delta + max(0, reused) < threshold
            and (node_taken is None or node_taken - max(0, reused) >= threshold)
        ):
            # The job cgroup does not see this memory, so cgroup-based room
            # checks undercount what the node holds.
            record = {"rank": self.rank, "phase": reg.phase, "numa_node": node, **egm}
            logger.warning(f"{LOG_TAG}_EGM_UNCHARGED {json.dumps(record, sort_keys=True)}")

    def _mount_on(self, base: _Registration, reg: _Registration, fit: bool = False) -> None:
        with self._node_serialized():
            if fit:
                self._register_fitted(
                    reg, False, lambda: self._mount_on_locked(base, reg, auto=True)
                )
            else:
                self._mount_on_locked(base, reg)

    def _mount_on_locked(self, base: _Registration, reg: _Registration, auto: bool = False) -> None:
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
        late_pending = (
            self.late_mode != "new_client"
            and self.late_auto is not None
            and self.late_auto_record is None
            and self._late_auto_upper_bound() > 0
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
            if share.startup_bytes > 0 or (
                share.late_bytes > 0 and self.late_mode == "same_client"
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
            if base is None and self.late_auto is not None:
                # The AUTO startup client was not opened (no room for it):
                # a late share that fits now gets a fitted client of its own.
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
        line = f"{LOG_TAG}_LATE_AUTO {json.dumps(self.late_auto_record, sort_keys=True)}"
        if planned > 0 and total == 0:
            why = bound.unreadable or "the job's memory bound"
            logger.warning(f"{line}; nothing is lent: limited by {why}")
        else:
            logger.info(line)

    def check_bindable(self) -> None:
        """Bind a short-lived thread to every NUMA node this rank may register on.

        Runs before model load, so a container without the capability fails
        there rather than after warmup. Every AUTO share owner is probed: its
        late size is known only after warmup.
        """
        for share in self.shares:
            if share.startup_bytes > 0 or share.late_bytes > 0 or self.late_auto is not None:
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
                # Only an AUTO size may shrink; a fixed size is refused when it does not fit.
                fit = self.late_auto is not None
                if base is not None:
                    self._mount_on(base, reg, fit=fit)
                elif self.egm:
                    lending = self._open_egm_late(reg)
                    unfinished.discard(share.numa_node)
                    if not lending:
                        break
                else:
                    self._open_client(reg, fit=fit)
                unfinished.discard(share.numa_node)
            if self.egm:
                self._egm_start_late_retry()
        finally:
            # Also after another socket's error: the pass does not run again.
            if not self._stop.is_set():
                self._retire_idle_clients(keep=unfinished)
        self._late_done = True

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

    # -- late EGM ---------------------------------------------------------------

    def _open_egm_late(self, reg: _Registration) -> bool:
        """Lend a late share as EGM. Returns False once lending on this rank has
        stopped for good (client cap).

        See `_lend_egm_locked` for how a share Mooncake cannot set up in one
        piece is still lent in full. A share that stays short is queued for
        the background retry.
        """
        with self._node_serialized():
            summary = self._lend_egm_locked(reg.phase, reg.share.numa_node, reg.bytes, EGM_ALIGN)
        if summary["short"] >= EGM_ALIGN and self._egm_stop is None:
            kept = {int(n): b for n, b in summary["kept"].items()}
            self._egm_late_short.append([reg.phase, reg.share.numa_node, summary["short"], kept])
        return self._egm_stop is None

    def _egm_late_retry_loop(self, interval: float, passes: int) -> None:
        """Retry the late EGM shares that stayed short, every ``interval``
        seconds, at most ``passes`` times.

        Each retry asks only for the bytes still unlent. Memory the earlier
        failures left kept counts as growth already made, so the share never
        grows the job beyond its plan; it is also the first memory a retry on
        that node reuses.
        """
        for attempt in range(1, passes + 1):
            if self._stop.wait(interval) or self._egm_stop is not None:
                return
            with self._node_serialized():
                for entry in self._egm_late_short:
                    phase, home, short, kept = entry
                    if short < EGM_ALIGN or self._stop.is_set():
                        continue
                    summary = self._lend_egm_locked(
                        f"{phase}_retry{attempt}", home, short, EGM_ALIGN, carried=kept
                    )
                    entry[2] = short - summary["lent"]
                    entry[3] = {int(n): b for n, b in summary["kept"].items()}
            left = sum(entry[2] for entry in self._egm_late_short)
            if left < EGM_ALIGN or self._egm_stop is not None:
                break
        left = sum(entry[2] for entry in self._egm_late_short)
        record = {
            "rank": self.rank,
            "short": left,
            "kept": sum(sum(entry[3].values()) for entry in self._egm_late_short),
            "egm_stop": self._egm_stop,
        }
        if left >= EGM_ALIGN:
            logger.error(f"{LOG_TAG}_EGM_LATE_INCOMPLETE {json.dumps(record, sort_keys=True)}")
        else:
            logger.info(f"{LOG_TAG}_EGM_LATE_COMPLETE {json.dumps(record, sort_keys=True)}")

    def _egm_start_late_retry(
        self, interval: float = EGM_LATE_RETRY_SECONDS, passes: int = EGM_LATE_RETRY_PASSES
    ) -> None:
        if not any(entry[2] >= EGM_ALIGN for entry in self._egm_late_short):
            return

        def target():
            try:
                self._egm_late_retry_loop(interval, passes)
            except _Stopped:
                return
            except BaseException as error:  # noqa: BLE001 - nobody to raise to
                logger.error(f"{LOG_TAG}_FAILED phase=late_retry rank={self.rank}: {error}")

        with self._lock:
            # No retry once close has begun: close joins only a thread it sees.
            if self._stop.is_set():
                return
            self._egm_late_retry_thread = threading.Thread(
                target=target, name="store-host-donor-late-retry", daemon=True
            )
            self._egm_late_retry_thread.start()

    def _egm_settle(self, node: int) -> float:
        """Wait until the job cgroup and NUMA node ``node`` hold still after a
        failed EGM setup (at most `EGM_SETTLE_SECONDS`). Returns the seconds
        waited. A retry sized while the driver is still returning pages could
        take new memory instead of reusing the kept memory."""
        if EGM_SETTLE_INTERVAL <= 0:
            return 0.0
        start = time.monotonic()

        def read():
            return (self._job_memory().get("nonfile"), self._meminfo(node).get("MemFree"))

        last = read()
        while time.monotonic() - start < EGM_SETTLE_SECONDS:
            if self._stop.wait(EGM_SETTLE_INTERVAL):
                break
            now = read()
            if all(
                a is None or b is None or abs(a - b) < EGM_SETTLE_STILL_BYTES
                for a, b in zip(last, now)
            ):
                break
            last = now
        return round(time.monotonic() - start, 3)

    @staticmethod
    def _egm_next_size(
        remaining: int,
        kept: int,
        usable: Optional[int],
        last_failed: Optional[int],
        failed_kept: int = 0,
    ) -> int:
        """Bytes the next EGM setup on one NUMA node asks for (before clamps)."""
        if last_failed is None:
            return remaining
        if kept > 0 or usable is not None:
            size = kept + max(0, (usable or 0) - EGM_USABLE_MARGIN)
            # Segments are whole EGM_ALIGN units: round up, so the kept memory
            # is reused in full rather than leaving a stranded part.
            size = -(-size // EGM_ALIGN) * EGM_ALIGN
        else:
            size = last_failed // 2
        if size < last_failed:
            return size
        if size == last_failed and kept >= failed_kept + EGM_ALIGN:
            # The size failed before the failure left this memory kept: now
            # only the last partial unit is new, so it is worth one more try.
            return size
        # Never repeat a size that already failed with no more memory known:
        # the kept memory alone is the likeliest to back a segment.
        return kept if 0 < kept < last_failed else last_failed // 2

    def _egm_make_room(self, node: int, want: int) -> int:
        """Push page cache off NUMA node ``node`` until about ``want`` bytes are
        free (leaving the floor). Returns the bytes it asked the kernel to
        free. Never asks for more than the node holds in reclaimable cache
        above the floor; a failed reclaim only leaves less free memory."""
        if self._egm_reclaim is None or want <= 0:
            return 0
        info = self._meminfo(node)
        free, obtainable = info.get("MemFree"), node_obtainable_bytes(info)
        if free is None or obtainable is None:
            return 0
        floor = max(NODE_HEADROOM_BYTES, EGM_NUMA_FLOOR_BYTES)
        need = min(want, obtainable - floor) - free
        if need < EGM_RECLAIM_MIN_BYTES:
            return 0
        need = need // _GIB * _GIB
        started = time.monotonic()
        error = None
        reclaim = self._egm_reclaim
        try:
            self._run_bound(node, lambda: reclaim(node, need), f"store-host-donor-reclaim-n{node}")
        except (OSError, RuntimeError, ValueError) as exc:
            # The lend goes on with what is free.
            error = f"{type(exc).__name__}: {exc}"
        record = {
            "rank": self.rank,
            "numa_node": node,
            "asked": need,
            "free_before": free,
            "free_after": self._meminfo(node).get("MemFree"),
            "seconds": round(time.monotonic() - started, 2),
            "error": error,
        }
        logger.info(f"{LOG_TAG}_EGM_RECLAIM {json.dumps(record, sort_keys=True)}")
        return need

    def _egm_reuse_cap(self, size: int) -> Tuple[int, bool]:
        """Cut a setup that would reuse kept memory to what the job cgroup can
        take as fresh memory. Returns (size, whether it was cut).

        The kept memory is charged already, so the cgroup check refuses a
        retry of the kept size whenever the cgroup has less room than that.
        Each segment is cut to the room less `EGM_REUSE_CGROUP_MARGIN`: the
        driver backs it from the kept memory and the room stays for the next
        one, and even a segment of fresh memory cannot pass the limit.
        """
        job = self._job_memory()
        limit, nonfile = job.get("limit"), job.get("nonfile")
        if limit is None or nonfile is None or size <= limit - nonfile:
            return size, False
        room = max(0, limit - nonfile - EGM_REUSE_CGROUP_MARGIN)
        return room // EGM_ALIGN * EGM_ALIGN, True

    def _lend_egm_locked(
        self,
        phase: str,
        home: int,
        planned: int,
        min_segment: int,
        carried: Optional[Mapping[int, int]] = None,
    ) -> Dict[str, Any]:
        """Lend ``planned`` bytes of EGM, starting on NUMA node ``home``, as one
        or more segments. Call with the node lock held.

        A failed setup leaves what it took charged to the job, and the driver
        hands that memory to this process's next allocation on the node. So
        after a failure the lend is retried on the same node at once, sized
        from that kept memory plus the node's free large blocks, and the part
        the node cannot back moves to the node's other NUMA nodes.

        The job grows by at most ``planned``: each setup asks for no more than
        the plan less what the job has grown by since the call started (lent
        segments and memory failed setups kept, re-measured from the job
        cgroup after each failure), plus the memory kept on the node it is
        placed on, which it reuses first. ``carried`` is memory an earlier
        call for the same plan left kept, per node: it counts as growth
        already made and may be reused on its node, but it never relaxes the
        NUMA headroom check. The last segment may be smaller than
        ``min_segment`` (down to `EGM_ALIGN`) when it completes the plan.

        A retry that reuses kept memory and does not fit the cgroup room is
        cut into segments that do (see `_egm_reuse_cap`), as long as
        `EGM_REUSE_CLIENT_RESERVE` clients stay unopened. A segment after
        which the cgroup grew by the kept bytes it should have reused stops
        reuse on its node for the rest of the call.

        Returns the summary that is also logged.
        """
        align = EGM_ALIGN
        planned = max(0, planned) // align * align
        min_segment = max(align, min_segment // align * align)
        nodes = [home] + [n for n in self.numa_nodes if n != home]
        job_start = self._job_memory().get("nonfile")
        lent, failures = 0, 0
        # Kept memory from earlier calls may have been reused by another
        # process since: only this call's failures count.
        self._egm_kept = {}
        carry: Dict[int, int] = {int(n): max(0, int(b)) for n, b in (carried or {}).items()}

        def grown() -> int:
            return lent + sum(self._egm_kept.values()) + sum(carry.values())

        def completes(left: int) -> bool:
            return left >= min_segment or (lent > 0 and left >= align)

        segments: List[Dict[str, Any]] = []
        refused: List[Dict[str, Any]] = []
        # Per node: True once a segment of this call there was backed by the
        # kept memory, False once one was not (no more reuse on that node).
        reuse_seen: Dict[int, bool] = {}
        reuse_cuts = 0
        for node in nodes:
            last_failed: Optional[int] = None
            failed_kept = 0
            fails = 0
            while completes(planned - lent) and not self._stop.is_set():
                if self._egm_stop is None and self._egm_live_clients() >= EGM_MAX_CLIENTS:
                    self._egm_stop = "egm_client_cap"
                if self._egm_stop is not None:
                    break
                remaining = planned - lent
                kept = self._egm_kept.get(node, 0)
                pooled = kept + carry.get(node, 0)
                # Kept memory the next setup here is expected to reuse.
                reusable = kept
                if reuse_seen.get(node) is False:
                    reusable, pooled = 0, 0
                # The setup reuses this node's kept memory first, so it grows
                # the job by at most size - kept.
                budget = planned - grown() + pooled
                self._egm_make_room(node, remaining)
                usable = self._egm_usable(node)
                size = self._egm_next_size(remaining, pooled, usable, last_failed, failed_kept)
                obtainable = node_obtainable_bytes(self._meminfo(node))
                if obtainable is not None:
                    size = min(
                        size,
                        obtainable + reusable - max(NODE_HEADROOM_BYTES, EGM_NUMA_FLOOR_BYTES),
                    )
                size = max(0, min(size, remaining, budget)) // align * align
                cut = False
                if pooled > 0 and size >= align:
                    wanted = size
                    size, cut = self._egm_reuse_cap(size)
                    if cut:
                        reuse_cuts += 1
                        why = None
                        if size < max(align, min(wanted, EGM_REUSE_MIN_SEGMENT)):
                            why = "cgroup room too small to reuse kept memory"
                        elif self._egm_live_clients() >= EGM_MAX_CLIENTS - EGM_REUSE_CLIENT_RESERVE:
                            why = "client reserve reached while reusing kept memory"
                        if why is not None:
                            job = self._job_memory()
                            refused.append(
                                {
                                    "numa_node": node,
                                    "bytes": wanted,
                                    "error": f"{LOG_TAG}: {why} (limit={job.get('limit')}, "
                                    f"held={job.get('nonfile')})",
                                }
                            )
                            break
                # A segment cut to the cgroup room may be below min_segment: the
                # rest of the kept memory follows in the next one.
                if size < (align if cut else (min_segment if size < remaining else align)):
                    break
                reg = _Registration(phase, DonorShare(node, 0, size), size)
                free_before = self._meminfo(node).get("MemFree")
                job_before = self._job_memory().get("nonfile")
                try:
                    self._open_egm_client_locked(reg, reused=min(reusable, size))
                except EgmSetupError as error:
                    failures, fails, last_failed, failed_kept = (
                        failures + 1,
                        fails + 1,
                        size,
                        pooled,
                    )
                    settled = self._egm_settle(node)
                    free_after = self._meminfo(node).get("MemFree")
                    job_after = self._job_memory().get("nonfile")
                    if job_before is not None and job_after is not None:
                        taken, basis = job_after - job_before, "job_cgroup"
                    elif free_before is not None and free_after is not None:
                        taken, basis = free_before - free_after, "numa_memfree"
                    else:
                        taken, basis = 0, "unknown"
                    kept = kept + max(0, min(size, taken))
                    if job_start is not None and job_after is not None:
                        # Re-measure: all kept memory is job growth not lent.
                        others = sum(b for n, b in self._egm_kept.items() if n != node)
                        unlent = job_after - job_start - lent
                        kept = max(0, min(kept, unlent - others))
                    self._egm_kept[node] = kept
                    record = {
                        "rank": self.rank,
                        "phase": phase,
                        "numa_node": node,
                        "home": home,
                        "requested": size,
                        "failure": fails,
                        "kept": kept,
                        "kept_basis": basis,
                        "settle_seconds": settled,
                        "usable_before": usable,
                        "numa_memfree_after": free_after,
                        "lent_so_far": lent,
                        "planned": planned,
                        "error": str(error),
                    }
                    logger.warning(f"{LOG_TAG}_EGM_LEND_RETRY {json.dumps(record, sort_keys=True)}")
                    if fails >= EGM_LEND_FAILS_PER_NODE:
                        break
                    continue
                except RuntimeError as error:
                    # Headroom, cgroup or client-cap refusals: this node takes no more now.
                    refused.append({"numa_node": node, "bytes": size, "error": str(error)})
                    break
                with self._lock:
                    registered = reg in self._registrations
                if not registered:
                    break
                lent += reg.bytes
                missed = False
                expect = min(pooled, reg.bytes)
                if expect > 0:
                    job_now = self._job_memory().get("nonfile")
                    if job_before is not None and job_now is not None:
                        # Growth beyond the segment's fresh bytes: the driver
                        # backed it with new memory, not the kept memory.
                        fresh = job_now - job_before - (reg.bytes - expect)
                        missed = fresh > max(align, expect // 2)
                        reuse_seen[node] = not missed
                        if missed:
                            record = {
                                "rank": self.rank,
                                "phase": phase,
                                "numa_node": node,
                                "bytes": reg.bytes,
                                "expected_reuse": expect,
                                "cgroup_delta": job_now - job_before,
                            }
                            logger.warning(
                                f"{LOG_TAG}_EGM_REUSE_MISS {json.dumps(record, sort_keys=True)}"
                            )
                if not missed and reuse_seen.get(node) is not False:
                    reused = min(carry.get(node, 0), reg.bytes)
                    if reused:
                        carry[node] -= reused
                    self._egm_kept[node] = max(0, kept - (reg.bytes - reused))
                segments.append(
                    {
                        "numa_node": node,
                        "bytes": reg.bytes,
                        "segment": reg.segment_name,
                        "kept_reused": 0 if missed else min(reusable, reg.bytes),
                    }
                )
            if self._egm_stop is not None or not completes(planned - lent):
                break
        job_end = self._job_memory().get("nonfile")
        growth = None if job_start is None or job_end is None else job_end - job_start
        kept_now = {
            str(n): self._egm_kept.get(n, 0) + carry.get(n, 0)
            for n in set(self._egm_kept) | set(carry)
            if self._egm_kept.get(n, 0) + carry.get(n, 0)
        }
        summary = {
            "rank": self.rank,
            "phase": phase,
            "home": home,
            "planned": planned,
            "lent": lent,
            "short": planned - lent,
            "failures": failures,
            "segments": segments,
            "refused": refused,
            "kept": kept_now,
            "cgroup_growth": growth,
            "max_growth": planned,
            "egm_stop": self._egm_stop,
            "reuse": {"seen": {str(n): v for n, v in reuse_seen.items()}, "cuts": reuse_cuts},
        }
        quiet = not (failures or refused or summary["short"] >= min_segment)
        (logger.info if quiet else logger.warning)(
            f"{LOG_TAG}_EGM_LATE_LEND {json.dumps(summary, sort_keys=True)}"
        )
        if sum(kept_now.values()) > EGM_KEPT_REPORT_BYTES or (
            growth is not None and growth > lent + EGM_KEPT_REPORT_BYTES
        ):
            # Charged to the job but not lent: the next lend on that node
            # reuses it first.
            logger.warning(f"{LOG_TAG}_EGM_KEPT {json.dumps(summary, sort_keys=True)}")
        return summary

    # -- GPU lend -------------------------------------------------------------

    def register_gpu_lend(self) -> None:
        """Mount this rank's ``gpu_lend`` (after the final executor's warmup).

        A no-op without one, or once mounted.
        """
        if self.gpu_lend_plan is None or self._gpu_lend is not None or self._stop.is_set():
            return
        lend = self._gpu_lend_factory(
            self.gpu_lend_plan,
            master=self.master,
            metadata_server=self.metadata_server,
            hostname=self._hostname(),
            device=self._current_device(),
            rank=self.rank,
        )
        lend.mount()
        with self._lock:
            self._gpu_lend = lend

    @property
    def has_late(self) -> bool:
        if self.late_auto is not None and self.late_auto_record is None:
            return True
        return any(share.late_bytes > 0 for share in self.shares)

    def register_late(self) -> None:
        """Register the late portion now (after warmup, before serving).

        Raises TimeoutError once a setup or mount has run with the node lock
        held for over ``STARTUP_TIMEOUT_S`` seconds (time queued behind other
        owners does not count). The donor then stays open, since the
        registration can still finish, as after a startup timeout, and a
        second call raises while it runs.
        """
        self.wait_startup()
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
            if self._late_thread is not None and self._late_thread.is_alive():
                raise RuntimeError(f"{LOG_TAG}: a late registration is still running")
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
            self._late_thread = thread
        try:
            thread.start()
        except BaseException:
            # Never started: close() must not wait on it, so the startup
            # registrations stay releasable.
            with self._lock:
                self._late_thread = None
            raise

    # -- shutdown -------------------------------------------------------------

    def close(self) -> bool:
        """Release every registration, mounted segments before their client. Idempotent.

        Returns False when some memory could not be released; it then stays
        registered and allocated until the process exits.
        """
        self.retire_requested = True
        with self._close_lock:
            return self._close_locked()

    def _close_locked(self) -> bool:
        if self._closed:
            return True
        self._stop.set()
        # The late thread may start the EGM retry thread, so it is joined first.
        for name in ("_late_thread", "_startup_thread", "_egm_late_retry_thread"):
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
        ok = True
        with self._lock:
            lend = self._gpu_lend
        if lend is not None:
            # Retired before its buffer is freed; kept when retiring fails.
            if lend.close():
                with self._lock:
                    self._gpu_lend = None
            else:
                ok = False
        with self._lock:
            pending = list(self._registrations)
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
            "gpu_lend_bytes": self._gpu_lend.bytes if self._gpu_lend is not None else 0,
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
    **donor_kwargs,
) -> Optional[StoreHostDonor]:
    """Create this process's donor from ``llm_args.store_host_donor`` and start
    its startup registrations. Returns None when the feature is off.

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
        # The lock comes from the same environment the check above read.
        lock_path, named = node_lock_path(environ)
        if named:
            donor_kwargs["node_lock"] = lock_path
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
    """(late_auto, fixed late bytes per node) of a config.

    ``auto`` sizes the late portion from the ``late_auto`` budget; anything
    else is a fixed size per node.
    """
    if config.late_size_per_node == "auto":
        if config.late_auto is None:
            raise ValueError(f"{LOG_TAG}: late_size_per_node 'auto' needs late_auto")
        return _late_auto_from_config(config.late_auto, environ), 0
    return None, _parse(config.late_size_per_node)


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
    auto, late = _late_sizing(config, environ)
    shares = plan_shares(startup, late, nodes, local_rank, local_size)
    pool = resolve_pool_settings(config.master, environ, timeout=config.master_timeout)
    master = pool.master
    if pool.protocol is not None and pool.protocol != config.protocol:
        raise ValueError(
            f"{LOG_TAG}: the pool from {pool.source} uses protocol {pool.protocol!r} but "
            f"store_host_donor.protocol is {config.protocol!r}; they must agree, and a "
            "donation needs an rdma pool or an nvlink pool (a tcp segment is committed only "
            "when the pool writes it, so no room check can hold)"
        )
    nvlink = config.protocol == NVLINK_PROTOCOL
    device_name = ""
    if shares and not nvlink:
        from .connectors.mooncake_store.master import resolve_donor_devices

        device_name = resolve_donor_devices(
            config.device_name, "store_host_donor.device_name", environ
        )
    gpu_lend = None
    if nvlink:
        from .connectors.mooncake_store.nvlink import (
            latch_nvlink_environment,
            require_egm_store_pool,
        )

        if shares and "store_factory" not in donor_kwargs:
            require_egm_store_pool()
        # Mooncake reads it when the first client is set up.
        latch_nvlink_environment(cast(MutableMapping[str, str], environ))
        lend_config = config.gpu_lend
        if lend_config is not None:
            from .connectors.mooncake_store.gpu_lend import GpuLendPlan

            size = _parse(lend_config.size_per_gpu)
            floor = lend_config.min_size_per_gpu
            gpu_lend = GpuLendPlan(
                size=size,
                min_size=size if floor is None else _parse(floor),
                reserve=_parse(lend_config.reserve),
                margin=_parse(lend_config.margin),
                bridge_path=lend_config.bridge_path,
                allocator_path=lend_config.allocator_path,
            )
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
        startup_per_node=startup,
        numa_nodes=nodes,
        gpu_lend=gpu_lend,
        **donor_kwargs,
    )
    plan = {
        "rank": rank,
        "local_rank": local_rank,
        "local_size": local_size,
        "numa_nodes": nodes,
        "startup_per_node": startup,
        "late_per_node": "auto" if auto is not None else late,
        "late_auto": None
        if auto is None
        else {k: v for k, v in auto.__dict__.items() if k != "head_hosts"}
        | {"head_hosts": list(auto.head_hosts) if auto.head_hosts else None},
        "owned": [share.__dict__ for share in shares],
        "master": master,
        "metadata_server": pool.metadata_server,
        "pool_source": pool.source,
        "late_mode": donor.late_mode,
        "late_delay_seconds": config.late_delay_seconds,
        "protocol": config.protocol,
        "gpu_lend": None if gpu_lend is None else gpu_lend.__dict__,
    }
    logger.info(f"{LOG_TAG}_PLAN {json.dumps(plan, sort_keys=True)}")
    return donor


atexit.register(close_active_donor)
