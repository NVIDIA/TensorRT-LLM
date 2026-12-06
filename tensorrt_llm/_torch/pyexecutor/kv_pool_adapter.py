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
"""The KV pool on one rank: the engine side of the `kv_pool` package.

Today a request's committed blocks stay on the GPU after the request ends, and the page manager drops the least
recently used ones whenever it needs slots. With the pool a block on a GPU can be the only copy, so the rank decides
what stays: it keeps a block with a keeper request cache and lets it go by closing that cache. The rules are in
`kv_pool.rank.keep`; this file connects them to the KV cache manager.

A server is given the pool with `kv_pool_config` in its yaml (see `KvPoolConfig`): that is the whole pool with all
three levels below. Each level also has an environment variable, which wins over the yaml, so that a single run can
take the pool apart or change a number without another yaml.

Three levels, each a switch on top of the one before:

- `TRTLLM_KV_POOL=1`: the rank keeps committed blocks and lets the oldest go below a low mark of free slots
  (`TRTLLM_KV_POOL_LOW`, `TRTLLM_KV_POOL_HIGH`, shares of the GPU's slots).
- `TRTLLM_KV_POOL_MASTER_FILE=<path all servers see>`: the rank reports what it holds to the pool's master and lets
  a kept chain go when the master says it lives on another rank. The first rank to claim the file starts the master
  as a child process.
- `TRTLLM_KV_POOL_MOVE=1`: blocks move. The rank gets its own transfer agent, registers its KV memory and
  `TRTLLM_KV_POOL_HOST_MEMORY` of host memory with it (one size, or a list with one size per rank), and
  - a context request takes the blocks it does not have from the ranks that have them (through the `kv-pool`
    connector, which uses the engine's asynchronous-load path), and
  - a rank that is short of free slots asks the master, pushes the blocks only it has to host memory on another
    node, and then lets them go.
- `TRTLLM_KV_POOL_TRANSPORT_PARAMS=name=value,name=value`: parameters for the transport backend of the rank's
  transfer agent, replacing its defaults (8 threads, no peer-failure handling: `ucx_error_handling_mode=none`).
  A value may hold commas (a comma starts a new parameter only before `name=`). `device_list=<card>,<card>` gives
  the pool's agent its own network devices, whatever UCX_NET_DEVICES says, so host blocks can move over RDMA cards
  while the engine's own transfer agent keeps the environment's devices (UCX_TLS must name the RDMA transport).
  `TRTLLM_KV_POOL_MAX_RANGE=<size>`: no address range handed to the agent is longer than this (default: no limit).
- `TRTLLM_KV_POOL_GPU_ROOM=ctx|all|none` (default `ctx`): which ranks lend spare room of their GPU to the pool.
  The master parks the oldest blocks of host memory there when host memory is below its free mark, so that a
  block is dropped only when no slot is free anywhere. `none`: nothing is parked and host memory keeps no margin.
- `TRTLLM_KV_POOL_SPARE_WINDOW=<seconds>` (default 30): room counts as spare when it stayed free of the rank's own
  use for this long, above the high mark and what admissions need.
- `TRTLLM_KV_POOL_HOST_FREE=<low>,<high>` (default `0.01,0.02`): the marks of free host slots, as shares of all
  host slots. Below the low mark the master parks or drops until the high mark is reached.
- In the yaml these settings are `transport_parameters`, `max_transfer_range`, `gpu_room`, `spare_window_s`,
  `host_free_low_mark` and `host_free_high_mark` of `kv_pool_config`.
- `TRTLLM_KV_POOL_GPU_ROOM` and `TRTLLM_KV_POOL_HOST_FREE` have to be the same on every server of a deployment:
  the master takes them from the rank that starts it, and every rank decides from its own value whether it lends
  room. The master's log has a warning for each rank whose values differ.
- `TRTLLM_KV_POOL_CHECK=1`, for correctness runs only: a rank reports a checksum of every block it writes, and
  compares every block it loads with the checksum its writer reported. A block that differs is logged as
  `KV pool CHECK MISMATCH` and fails the load before the request can resume. The checksums run on the GPU and stall the
  executor thread for some milliseconds per request, so the speed of such a run means nothing.

Context and generation servers use the pool differently (`TRTLLM_KV_POOL_ROLE`, or the role of
`kv_pool_config`; without either, a server with the `kv-pool` connector is a context server and any other server of
the pool a generation server).

- A context rank commits blocks into its tree, as it does without the pool, computes their keys, and keeps them
  with keeper caches over the tree's pages.
- A generation rank does as little as possible on its executor thread, because every rank of a generation server
  waits for the slowest one in each decode step. It commits nothing and hashes nothing: when a request's prompt
  blocks have arrived from the context rank it asks the master for their keys (the context rank reported them
  under the request's id), reports its slots, and when the request ends its own cache, closed to new work, is the
  keeper.

Parked blocks. A rank that lends room gets park orders from the master: blocks at rest in host memory that it takes
into a keeper with new slots of its own GPU (`_take_park`). The keeper is made at the poll that sees the order; the
bytes are copied by a load thread, after the requests that wait for a load, and the master hears `parked` when they
are in place. Such a keeper is read by other ranks, and by this rank's own requests through a copy inside the GPU;
it is the first to go when this rank needs the room, and nothing of it is moved then. Free slots that admitted
requests have reserved for their completion and not allocated yet are not lent, and an order that would take them is
refused.

Threads. The page manager has no locks, so everything that touches it runs on the executor thread: the two polls,
commit and release. Bytes move on the pool's own threads, in calls that do not hold the interpreter lock. Messages to
the master leave in one order, each after the GPU work that wrote its blocks has finished.
"""

import collections
import itertools
import os
import queue
import socket
import threading
import time

import numpy as np
import torch

from kv_pool.client.link import RankLink
from kv_pool.master.launch import ensure_master
from kv_pool.master.mirror import CHAIN, DROP, HINT, LET_GO, ON_GPU, ON_HOST, PARK, PUSH
from kv_pool.master.server import host_free_setting
from kv_pool.mover.nixl import (
    IMPORT_DELAY_ENV,
    READ,
    VRAM,
    WRITE,
    HostMemory,
    Layout,
    LocalCopier,
    NixlMover,
    gpu_numa_node,
    host_layout,
    vmm_unit,
)
from kv_pool.rank.keep import ROOM_EVERY_S, KeptBlocks, lends

from ..._utils import mpi_rank, mpi_world_size
from ...logger import logger

_UNITS = {
    "": 1,
    "b": 1,
    "kib": 1 << 10,
    "mib": 1 << 20,
    "gib": 1 << 30,
    "tib": 1 << 40,
    "kb": 10**3,
    "mb": 10**6,
    "gb": 10**9,
    "tb": 10**12,
}
# A read is not started this close to the end of its lease.
_LEASE_MARGIN_S = 20.0
# A park copy that has not started this long after its order is not started: the master gives the order up soon after.
_PARK_START_S = 60.0
# A park order that waited this long for the poll that takes it is refused: the master gives up the orders of a rank
# that does not poll (after 3 s without a room report), so the copy would be for nothing.
_PARK_TAKE_S = 2.0
# Blocks a park copy moves at a time. Between two such pieces it gives way to a request that waits for its load.
_PARK_CHUNK = 256
# Order of the load queue: stopping, then the loads of requests, then park copies.
_STOP, _LOAD, _PARK = 0, 1, 2
# Check mode: blocks summed at a time (their bytes are copied once), and the multiplier of the word weights.
_CHECK_CHUNK = 32
_CHECK_MIX = -7046029254386353131
# Requests remembered as recomputing after a failed load (no load is offered to them again): far more than are ever
# in flight on one rank.
_REFUSED_MAX = 65536

_LOCAL = None
# What the server's `kv_pool_config` asks for, under the names of the environment variables that mean the same.
_CONFIG = {}


def configure(config) -> None:
    """Apply the server's `kv_pool_config` to this process. Call before the KV cache manager is built."""
    _CONFIG.clear()
    if config is None:
        return
    _CONFIG.update(
        TRTLLM_KV_POOL="1",
        TRTLLM_KV_POOL_MASTER_FILE=str(config.master_address_file),
        TRTLLM_KV_POOL_MOVE="1",
        TRTLLM_KV_POOL_HOST_MEMORY=str(config.host_memory),
        TRTLLM_KV_POOL_LOW=str(config.free_low_mark),
        TRTLLM_KV_POOL_HIGH=str(config.free_high_mark),
        TRTLLM_KV_POOL_LOAD_WORKERS=str(config.load_workers),
        TRTLLM_KV_POOL_CHECK="1" if config.check else "0",
        TRTLLM_KV_POOL_ROLE=str(config.role),
        TRTLLM_KV_POOL_GPU_ROOM=str(config.gpu_room),
        TRTLLM_KV_POOL_SPARE_WINDOW=str(config.spare_window_s),
        TRTLLM_KV_POOL_HOST_FREE=f"{config.host_free_low_mark},{config.host_free_high_mark}",
        TRTLLM_KV_POOL_TRANSPORT_PARAMS=",".join(
            f"{k}={v}" for k, v in config.transport_parameters.items()
        ),
        TRTLLM_KV_POOL_MAX_RANGE=str(config.max_transfer_range),
    )


def set_default_role(role: str) -> None:
    """The role of this server if neither the yaml nor the environment names one."""
    _CONFIG.setdefault("TRTLLM_KV_POOL_ROLE", role)


def setting(name: str, default: str = "") -> str:
    """A pool setting: the environment variable `name` if it is set, else what `kv_pool_config` asked for."""
    value = os.environ.get(name)
    if value is None or value == "":
        value = _CONFIG.get(name, default)
    return value


def configured_role():
    """'context' or 'generation' when the server knows its role in the pool, else None."""
    return setting("TRTLLM_KV_POOL_ROLE") or None


def request_ref(request):
    """The id that the context and the generation request of one user request share, or None."""
    params = getattr(request, "py_disaggregated_params", None)
    return getattr(params, "disagg_request_id", None) if params is not None else None


def kv_pool_enabled() -> bool:
    return setting("TRTLLM_KV_POOL", "0") not in ("", "0")


def local_adapter():
    """The adapter of the KV cache manager that serves requests in this process, once it has polled."""
    return _LOCAL


def parse_size(text) -> int:
    text = str(text).strip().lower()
    num = text.rstrip("abcdefghijklmnopqrstuvwxyz")
    return int(float(num) * _UNITS[text[len(num) :]]) if num else 0


def transport_params(text) -> dict:
    """`name=value,name=value` -> dict. A comma starts a new parameter only before `name=`, so a value may hold
    commas (`device_list=mlx5_0,mlx5_1`)."""
    import re

    items = re.split(r",(?=\s*[A-Za-z_][A-Za-z0-9_]*=)", str(text or ""))
    return dict(item.strip().split("=", 1) for item in items if "=" in item)


def host_memory_of(text, rank: int) -> int:
    """Host memory of one rank of a server, in bytes.

    `text` is one size for every rank ("224GiB"), or a list with one size per rank in rank order, the last one
    repeating ("190GiB,190GiB,190GiB,190GiB,268GiB"): ranks that share their node with other large processes lend
    less.
    """
    parts = [part for part in str(text).split(",") if part.strip()]
    return parse_size(parts[min(int(rank), len(parts) - 1)]) if parts else 0


class Grant:
    """Where the blocks of a request are, and the lease that keeps them there."""

    __slots__ = ("lease", "n", "src", "kind", "slot", "deadline", "started", "sums")

    def __init__(self, lease, n, src, kind, slot, deadline, sums=None):
        self.lease, self.n, self.src, self.kind, self.slot, self.deadline = (
            lease,
            n,
            src,
            kind,
            slot,
            deadline,
        )
        self.started = False
        self.sums = sums  # check mode: the checksum of each block, from its writer


class _ParkJob:
    """A park order on its way through the load threads: the keeper, and the pieces still to copy."""

    __slots__ = (
        "pid",
        "kid",
        "steps",
        "at",
        "slots",
        "ready",
        "queued_at",
        "wait_s",
        "copy_s",
        "nbytes",
    )

    def __init__(self, pid, kid, steps, slots, ready, queued_at):
        self.pid, self.kid, self.slots, self.ready, self.queued_at = (
            pid,
            kid,
            slots,
            ready,
            queued_at,
        )
        self.steps = steps  # (source rank, its host slots, this GPU's slots), at most _PARK_CHUNK blocks each
        self.at = 0  # the next step
        self.wait_s = self.copy_s = 0.0
        self.nbytes = 0


class _Timer:
    """Adds the time of a `with` block to a row [calls, seconds, longest]."""

    __slots__ = ("row", "t0")

    def __init__(self, row):
        self.row = row

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        dt = time.perf_counter() - self.t0
        row = self.row
        row[0] += 1
        row[1] += dt
        if dt > row[2]:
            row[2] = dt
        return False


class _Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.loads = self.load_failed = self.load_bytes = self.pushes = self.push_failed = (
            self.push_bytes
        ) = 0
        self.load_recomputed = 0
        self.wait_s = self.wait_max = self.read_s = self.read_max = self.push_s = self.push_max = (
            0.0
        )
        self.acquires = self.acquire_blocks = 0
        self.acquire_s = self.acquire_max = 0.0
        self.summed = self.checked = self.mismatch = self.loaded_for_check = 0
        self.sum_s = 0.0
        self.parks = self.park_failed = self.park_blocks = self.park_bytes = 0
        self.park_wait_s = self.park_wait_max = self.park_s = self.park_max = 0.0
        # loads by where the blocks were: another rank's GPU, another rank's host memory, this rank
        self.from_gpu_bytes = self.from_host_bytes = self.from_self_bytes = 0
        self.from_gpu_s = self.from_host_s = self.from_self_s = 0.0
        self.first_touch = 0
        self.import_wait_s = 0.0


class KvPoolAdapter(KeptBlocks):
    def __init__(self, manager, lookahead: int):
        self.manager = manager
        env = setting
        self.master_file = env("TRTLLM_KV_POOL_MASTER_FILE") or None
        self.move = bool(self.master_file) and env("TRTLLM_KV_POOL_MOVE", "0") not in ("", "0")
        # Which ranks lend spare room of their GPU. A wrong value of this or of the host marks stops the server
        # here: a master that is started with it would stop, and every rank would then run without a master.
        lend = lends(
            env("TRTLLM_KV_POOL_GPU_ROOM", "ctx"),
            "generation" if env("TRTLLM_KV_POOL_ROLE") == "generation" else "context",
        )
        host_free_setting(env("TRTLLM_KV_POOL_HOST_FREE"))
        super().__init__(
            manager.tokens_per_block,
            lookahead,
            free_share=self._gpu_free_share,
            destroy=self._close_keeper,
            low=float(setting("TRTLLM_KV_POOL_LOW", "0.10")),
            high=float(setting("TRTLLM_KV_POOL_HIGH", "0.20")),
            total_slots=self._gpu_slots,
            request_leave=self._request_leave,
            lend=lend and self.move,
            spare_window=float(env("TRTLLM_KV_POOL_SPARE_WINDOW", "30")),
            reserved=self._gpu_reserved,
        )
        self.host_bytes = (
            host_memory_of(env("TRTLLM_KV_POOL_HOST_MEMORY", "0"), mpi_rank()) if self.move else 0
        )
        self.load_workers = max(1, int(env("TRTLLM_KV_POOL_LOAD_WORKERS", "2")))
        self.acquire_timeout = float(env("TRTLLM_KV_POOL_ACQUIRE_TIMEOUT", "0.5"))
        self.check = self.move and env("TRTLLM_KV_POOL_CHECK", "0") not in ("", "0")
        # A generation rank: no commit, no keys of its own, the request's cache is the keeper.
        self.light_gen = env("TRTLLM_KV_POOL_ROLE") == "generation"
        # request reference -> [request, slots, since, cache]: received blocks whose keys were asked for. `cache` is
        # the request's cache if the request ended before the answer came: it is held until then.
        self._awaiting = {}
        self._views = None  # check mode: this GPU's KV memory as 64-bit words per slot, with the checksum weights
        self.link = None
        self.mover = None
        # Only the KV cache manager that serves requests joins the pool. The creator sets this; the manager of the
        # estimation build, which is torn down after its dummy requests, keeps blocks on its own.
        self.serving = False
        self.gpu = None  # Layout of this rank's KV memory
        self._host_memory = None
        self._state = "idle"  # idle, connecting, ready, failed
        self._device = None
        self._total = 0
        self._reports = (
            collections.deque()
        )  # (CUDA event or None, call): messages to the master, in order
        # (order, number, job): the loads of requests in the order they came, park copies after them
        self._load_q = queue.PriorityQueue()
        self._load_seq = itertools.count()
        self._loads_waiting = 0  # loads of requests that no load thread has taken yet
        self._park_done = []  # (keeper id, ok): park copies that ended and were reported to the master
        self._parks_open = 0  # park orders taken whose copy has not ended
        self._room_asked_at = 0.0
        self._stopping = False
        self._push_q = queue.Queue()
        self._threads = []
        self._lock = threading.Lock()
        self._peer_lock = threading.Lock()
        self._peers = {}  # master's rank number -> (GPU layout, host layout)
        self._load_pending = set()
        self._load_done = {}  # request id -> failed
        self._load_announced = set()
        self._load_failed = set()
        # requests whose load failed and that the engine recomputes: no load is offered to them again. Request ids
        # are never reused, so the oldest are simply forgotten past a bound.
        self._refused = collections.OrderedDict()
        self._recomputed_total = 0
        self._stats = _Stats()
        self._stats_at = time.monotonic()
        # Time the pool takes on the executor thread, by kind of work: every millisecond of it on a gen rank is a
        # millisecond added to a decode step.
        self._timers = {}
        self._tls = threading.local()
        logger.info(
            f"KV pool on this rank: keep on release, low mark {self.low}, high mark {self.high}, "
            f"look-ahead {self.lookahead}, master file {self.master_file}, blocks move: {self.move}, "
            f"host memory {self.host_bytes / 2**30:.1f} GiB, check mode: {self.check}, "
            f"role: {'generation' if self.light_gen else 'context'}, lends spare GPU room: {self.lend} "
            f"(free for {self.spare_window:.0f} s)"
        )

    # ------------------------------------------------------------ connecting
    def _start_connect(self) -> None:
        """First poll of the manager that serves requests: read the layout here, do the slow part on a thread."""
        global _LOCAL
        _LOCAL = self
        self._state = "connecting"
        self._device = torch.cuda.current_device()
        if self.move:
            from .connectors.kv_cache_layout import build_kv_cache_layout_v2

            layout = build_kv_cache_layout_v2(self.manager)
            if len(layout.groups) != 1:
                raise NotImplementedError(
                    "the KV pool moves blocks of models with one layer group only"
                )
            group = layout.groups[0]
            if not group.regions or len({r.num_slots for r in group.regions}) != 1:
                raise ValueError("KV pool requires every region to span the same page slots")
            regions = [(int(r.base), int(r.stride), int(r.size)) for r in group.regions]
            roles = collections.Counter(buf.role for r in group.regions for buf in r.buffers)
            logger.info(
                f"KV pool GPU layout: tokens_per_block={layout.tokens_per_block}, "
                f"bytes_per_page={group.bytes_per_page}, buffer_counts={dict(roles)}, "
                f"region_sizes_and_strides={[(size, stride) for _, stride, size in regions]}"
            )
            name = f"kvpool-{socket.gethostname()}-{os.getpid()}"
            self.gpu = Layout(
                VRAM,
                self._device,
                regions,
                int(layout.groups[0].regions[0].num_slots),
                name,
                socket.gethostname(),
            )
            # the unit the KV memory is mapped in: what a reader's transport imports at a time
            unit = vmm_unit(min(r[0] for r in regions))
            if unit:
                self.gpu.extra["unit"] = unit
            if self.lend and getattr(self.manager, "num_ugpus", 1) > 1:
                # a parked keeper has no request behind it that would say which part of the GPU its slots are in
                self.lend = False
                logger.info(
                    "KV pool: this rank lends no room, its KV memory is split by parts of the GPU"
                )
            if self.check:
                try:
                    self._views = self._make_views()
                except Exception as e:  # noqa: BLE001 - check mode must not take the server down
                    logger.warning(
                        f"KV pool: check mode is off, the KV memory cannot be viewed ({e!r})"
                    )
        t = threading.Thread(target=self._connect, name="kv_pool_connect", daemon=True)
        t.start()

    def _connect(self) -> None:
        t0 = time.monotonic()
        try:
            torch.cuda.set_device(self._device)
            node = socket.gethostname()
            name = f"kvpool-{node}-{os.getpid()}"
            info, host_slots, mover = None, 0, None
            if self.move:
                params = transport_params(setting("TRTLLM_KV_POOL_TRANSPORT_PARAMS"))
                mover = NixlMover(
                    name,
                    mpi_rank(),
                    mpi_world_size(),
                    params=params,
                    max_range=parse_size(setting("TRTLLM_KV_POOL_MAX_RANGE", "0")),
                )
                logger.info(
                    f"KV pool: transfer agent parameters {mover.backend}, longest range {mover.max_range} bytes; "
                    f"UCX_TLS={os.environ.get('UCX_TLS')} UCX_NET_DEVICES={os.environ.get('UCX_NET_DEVICES')}"
                    + (
                        f"; TEST HOOK {IMPORT_DELAY_ENV}={os.environ.get(IMPORT_DELAY_ENV)}"
                        if os.environ.get(IMPORT_DELAY_ENV)
                        else ""
                    )
                )
                mover.register(self.gpu)
                t1 = time.monotonic()
                host = None
                host_slots = self.host_bytes // self.gpu.block_bytes
                numa = gpu_numa_node(self._device)
                if host_slots:
                    # on the NUMA node of this rank's GPU: copies to and from host memory there are several times
                    # faster than to the other node
                    self._host_memory = HostMemory(
                        host_slots * self.gpu.block_bytes, numa_node=numa
                    )
                    host = host_layout(self._host_memory.address, host_slots, self.gpu, name, node)
                    mover.register(host)
                info = dict(agent=name, desc=mover.desc(), gpu=self.gpu, host=host, numa=numa)
                logger.info(
                    f"KV pool: transfer agent {name} registered {self.gpu.nslots} GPU slots "
                    f"(mapped in units of {self.gpu.extra.get('unit', 0) >> 20} MiB) in {t1 - t0:.1f} s "
                    f"and {host_slots} host slots ({host_slots * self.gpu.block_bytes / 2**30:.1f} GiB, NUMA node "
                    f"{self._host_memory.numa_node if self._host_memory is not None else None}; GPU on node {numa}) "
                    f"in {time.monotonic() - t1:.1f} s"
                )
            # A master this rank starts takes its two settings from here, so that the yaml reaches it too.
            names = ("TRTLLM_KV_POOL_GPU_ROOM", "TRTLLM_KV_POOL_HOST_FREE")
            settings = {name: setting(name) or "" for name in names}
            addr = ensure_master(self.master_file, log=self.master_file + ".log", settings=settings)
            link = RankLink(
                addr,
                name=name,
                node=node,
                host_slots=host_slots,
                info=info,
                lends=self.lend,
                settings=settings,
            )
            self.mover = mover
            if self.move:
                for i in range(self.load_workers):
                    self._spawn(self._drain_loads, f"kv_pool_load_{i}")
                self._spawn(self._drain_pushes, "kv_pool_push")
            self.link = link
            self.managed = self.move
            self._state = "ready"
            logger.info(
                f"KV pool: this rank is rank {link.rank} of the master at {addr[0]}:{addr[1]} "
                f"({time.monotonic() - t0:.1f} s to connect)"
            )
            if self.move:
                # Learn the other ranks now, while the servers start, not inside the first request's load. Ranks
                # attach at different moments, so look again for a while.
                quiet = 0
                for _ in range(150):
                    quiet = quiet + 1 if self._load_peers() == 0 else 0
                    if quiet >= 15 and len(self._peers) > 1:
                        break
                    time.sleep(2.0)
                logger.info(f"KV pool: this rank knows {len(self._peers)} ranks")
        except Exception as e:  # noqa: BLE001 - the rank keeps working on its own
            self._state = "failed"
            logger.warning(f"KV pool: no master ({e!r}); this rank keeps its blocks without one")

    def _spawn(self, target, name) -> None:
        t = threading.Thread(target=target, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    @property
    def ready(self) -> bool:
        return self._state == "ready"

    def timed(self, name: str) -> _Timer:
        """`with pool.timed("x"):` counts the block's time under x in the statistics line."""
        row = self._timers.get(name)
        if row is None:
            row = self._timers[name] = [0, 0.0, 0.0]
        return _Timer(row)

    def chain(self, request, tokens):
        if getattr(request, "py_kv_pool_keys", None) is not None:
            return request.py_kv_pool_keys
        with self.timed("keys"):
            return super().chain(request, tokens)

    # ----------------------------------------------- reports to the master
    def _report(self, event, call) -> None:
        self._reports.append((event, call))

    def _send_reports(self) -> None:
        q = self._reports
        while q:
            event, call = q[0]
            if event is not None and not event.query():
                return
            q.popleft()
            call()

    def report_commit(self, request, kv_cache, tokens) -> None:
        """After a commit: the new blocks are in this rank's tree. The master learns where they are once the GPU
        work that writes them, which is queued on the current stream, has finished."""
        # The slot table is read here, while the request is active. A keeper's own table stays empty.
        with self.timed("commit"):
            table = kv_cache.get_base_page_indices(0)
            done, upto = self.on_commit(request, tokens, kv_cache.num_committed_tokens, slots=table)
            link = self.link
            if link is not None and upto > done:
                keys = request.py_kv_pool_keys[done:upto]
                slots = np.asarray(table[done:upto], np.int64)
                ref = request_ref(request)
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream())
                self._report(
                    event,
                    lambda: link.have(
                        keys, slots, first=done, sums=self._sums_or_none(slots), ref=ref
                    ),
                )

    def announce_chain(self, request, keys) -> None:
        """Context rank: name the request's whole chain to the master as soon as the prompt is known, so that the
        generation rank's question for it is answered at once."""
        link = self.link
        if (
            link is None
            or not self.managed
            or not keys
            or getattr(request, "py_kv_pool_announced", False)
        ):
            return
        ref = request_ref(request)
        if ref is None:
            return
        request.py_kv_pool_announced = True
        self._report(None, lambda: link.chain_put(ref, keys))

    # --------------------------------------------- generation rank: no tree
    def report_received(self, request, kv_cache) -> None:
        """Generation rank: the request's prompt blocks have arrived from the context rank. Ask the master for
        their keys; the blocks are reported when the keys are here (`_on_chain`)."""
        link = self.link
        if link is None or not self.managed or link.closed:
            return
        ref = request_ref(request)
        n = self.num_keyed_tokens(request.prompt_len) // self.tokens_per_block
        if ref is None or n <= 0:
            return
        slots = np.asarray(kv_cache.get_base_page_indices(0)[:n], np.int64)
        if slots.size < n or (slots < 0).any():
            return
        request.py_kv_pool_ref = ref
        self._awaiting[ref] = [request, slots, time.monotonic(), None]
        self._report(None, lambda: link.chain(ref, n))

    def _on_chain(self, ref, keys) -> None:
        got = self._awaiting.pop(ref, None)
        if got is None:
            return
        request, slots, _, cache = got
        if keys is None:
            if cache is not None:
                cache.close()  # the request ended and the master does not know its chain: nothing is kept
            return
        with self.timed("received"):
            self.on_received(request, keys, slots)
            link = self.link
            self._report(None, lambda: link.took(ref, keys, slots, sums=self._sums_or_none(slots)))
            if cache is not None:
                # the request ended before the keys came: its cache was held for this moment
                kept, kid = self.adopt(request, cache)
                if kept:
                    self._report(None, lambda: link.kept(kept, slots, kid))
                else:
                    cache.close()

    def keep_received(self, request, kv_cache) -> bool:
        """Generation rank, before the request's cache would be closed: the cache itself becomes the keeper of the
        blocks the request received. True if the pool took the cache; the caller must then not close it."""
        with self.timed("release"):
            waiting = self._awaiting.get(getattr(request, "py_kv_pool_ref", None))
            if waiting is not None:
                # the keys are still on their way: hold the cache, `_on_chain` makes it the keeper
                waiting[3] = kv_cache
            else:
                slots = getattr(request, "py_kv_pool_slots", None)
                kept, kid = self.adopt(request, kv_cache)
                if not kept:
                    return False
                link = self.link
                if link is not None:
                    self._report(None, lambda: link.kept(kept, slots, kid))
            if kv_cache.is_active:
                # not resumed again: its pages stay held and nothing else is done with it
                kv_cache.suspend()
        return True

    def report_release(self, request, kv_cache, tokens, create_keeper, leave: bool = False) -> None:
        """Before the request's cache closes: leave a keeper, and tell the master the chain is kept here.

        `leave`: the engine closes this request to get its slots back (a preemption). The keeper is then only the
        way to hand the blocks over: the rank asks at once to let it go, and the slots are free a moment later.
        """

        def timed_keeper(keeper_id, keeper_tokens):
            with self.timed("keeper"):
                return create_keeper(keeper_id, keeper_tokens)

        with self.timed("release"):
            kept = self.on_release(request, kv_cache.num_committed_tokens, tokens, timed_keeper)
        link = self.link
        kid = self.by_last_key.get(kept[-1]) if kept else None
        if link is not None and kept:
            slots = np.asarray(self.slots_of(kept), np.int64)
            self._report(None, lambda: link.kept(kept, slots, kid))
        if leave and kid is not None and kid in self.keepers:
            if not self.managed:
                self._close(kid)
            elif not self.keepers[kid].ask:
                self._ask(self.keepers[kid])

    def _request_leave(self, end_key, kid, ask, keys, slots) -> None:
        link = self.link
        slots = np.asarray(slots, np.int64)
        self._report(None, lambda: link.leaving(end_key, kid, ask, keys, slots))

    # ------------------------------------------------------------------ poll
    def poll(self) -> None:
        with self.timed("poll"):
            self._poll()

    def _poll(self) -> None:
        if self._state == "idle" and self.master_file and self.serving:
            self._start_connect()
        link = self.link
        if link is not None:
            if link.closed:
                if self.managed:
                    # the master is gone: nobody reads from this GPU through a lease any more
                    self.managed = False
                    logger.warning(
                        "KV pool: the master is gone; this rank lets blocks go on its own from now on"
                    )
                self._reports.clear()
            with self.timed("poll_reports"):
                self._send_reports()
            with self.timed("poll_orders"):
                for order in link.orders():
                    if order[0] == HINT:
                        self.apply_hint(order[1], order[2])
                    elif order[0] == LET_GO:
                        self.apply_let_go(order[1], order[2], order[3])
                    elif order[0] == PUSH:
                        self._take_push(order)
                    elif order[0] == CHAIN:
                        self._on_chain(order[1], order[2])
                    elif order[0] == PARK:
                        self._take_park(order)
                    elif order[0] == DROP:
                        self.apply_drop(order[1])
        self._finish_parks()
        with self.timed("poll_marks"):
            super().poll()
        gone = self.take_gone()
        if link is not None and gone:
            self._report(None, lambda: link.gone(gone))
        if link is not None and self.managed:
            with self.timed("poll_room"):
                self._send_room(link)
        self._maybe_log()

    def _take_push(self, order) -> None:
        """A push order: the GPU slots are read here, on the executor thread; the bytes move on the push thread."""
        _, tid, end_key, kid, ask, parts = order
        named = self.push_slots(end_key, kid, ask)
        if named is None:
            link = self.link
            self._report(None, lambda: link.pushed(tid, False, void=True))
            return
        slots = np.asarray(named, np.int64)
        self._push_q.put(
            (tid, [(int(r), slots[pos], np.asarray(hs, np.int64)) for r, pos, hs in parts])
        )

    # ------------------------------------------- parked blocks in spare room
    def _take_park(self, order) -> None:
        """A park order: blocks at rest in host memory come into new slots of this GPU. The keeper that holds the
        slots is made here, on the executor thread; the bytes are copied by a load thread, which also reports."""
        _, pid, keys, parts = order
        link = self.link
        waited = link.park_waited(
            pid
        )  # since the order arrived: this thread may not have polled for a while
        with self.timed("park"):
            parts = [(int(r), np.asarray(hs, np.int64)) for r, hs in parts]
            kid = None
            if waited > _PARK_TAKE_S:
                self.counts["park_refused"] += 1
            elif (
                self.managed
                and self.mover is not None
                and sum(hs.size for _, hs in parts) == len(keys)
            ):
                kid = self.park(pid, keys, self._alloc_parked)
            if kid is None:
                # the order is old, this rank needs the room itself by now, or the page manager did not give the slots
                link.parked(pid, False)
                return
            try:
                slots = np.asarray(self.parked_slots(kid), np.int64)
                ready = torch.cuda.Event()
                # the allocation queued waits for the slots' previous users on the stream of the KV cache manager
                stream = getattr(self.manager, "_stream", None)
                ready.record(stream if stream is not None else torch.cuda.current_stream())
                steps, off = [], 0
                for r, hs in parts:
                    mine = slots[
                        off : off + hs.size
                    ]  # the keeper's slots for the blocks of this part, in its order
                    for a in range(0, hs.size, _PARK_CHUNK):
                        steps.append((r, hs[a : a + _PARK_CHUNK], mine[a : a + _PARK_CHUNK]))
                    off += hs.size
                job = _ParkJob(pid, kid, steps, slots, ready, time.monotonic() - waited)
            except Exception as e:  # noqa: BLE001 - the keeper would stay busy, and its slots lent, for ever
                logger.warning(
                    f"KV pool: park {pid} could not be queued ({e!r}); its blocks stay in host memory"
                )
                link.parked(pid, False, None, kid)
                self.park_done(kid, False)
                return
            with self._lock:
                self._parks_open += 1
            self._put_load(_PARK, job)

    def _alloc_parked(self, kid, n):
        """A keeper cache with n new slots of this GPU and the slots, or None. Executor thread."""
        try:
            with self.timed("park_alloc"):
                return self.manager.kv_pool_new_keeper(kid, n)
        except Exception as e:  # noqa: BLE001 - the order is refused, the blocks stay in host memory
            logger.warning(
                f"KV pool: no keeper with {n} new slots ({e!r}); the park order is refused"
            )
            return None

    def _finish_parks(self) -> None:
        """Park copies that have ended since the last poll. The master was told before the note was left here, so a
        keeper can be asked to leave from now on. One whose copy failed is closed here, on the executor thread."""
        if not self._park_done:
            return
        with self._lock:
            done, self._park_done = self._park_done, []
        for kid, ok in done:
            # without a master nobody was told, and nobody can read the keeper
            self.park_done(kid, ok and self.managed)

    def _park_step(self, job) -> None:
        """Load thread: copy blocks of a park order from host memory into the keeper's slots. A request that waits
        for its load goes first: the copy then stops after the piece it is at and goes back into the queue."""
        ok, ended = True, False
        t0 = time.monotonic()
        try:
            if job.at == 0:
                # as for a load: the slots' previous users have to be done before bytes are written into them
                job.ready.synchronize()
                t0 = time.monotonic()
                job.wait_s = t0 - job.queued_at
                if job.wait_s > _PARK_START_S:
                    raise RuntimeError("the park order is too old")
            me = self.link.rank
            while job.at < len(job.steps):
                if self._stopping:
                    raise RuntimeError("the rank is shutting down")
                r, host_slots, gpu_slots = job.steps[job.at]
                layout = self._peer(r, ON_HOST)
                if r == me:
                    job.nbytes += self._copier().copy(self.gpu, gpu_slots, layout, host_slots)
                else:
                    job.nbytes += self.mover.move(READ, self.gpu, gpu_slots, layout, host_slots)
                job.at += 1
                if self._loads_waiting > 0 and time.monotonic() - job.queued_at < _PARK_START_S:
                    break
            ended = job.at >= len(job.steps)
        except Exception as e:  # noqa: BLE001 - the blocks stay in host memory; the keeper is closed at the next poll
            ok, ended = False, True
            logger.warning(
                f"KV pool: park {job.pid} failed ({e!r}); its blocks stay in host memory"
            )
        job.copy_s += time.monotonic() - t0
        if not ended:
            self._put_load(_PARK, job)
            return
        # First the report, then the note for the executor: the master has to hear of the keeper before this rank
        # can ask to let it go.
        try:
            self.link.parked(job.pid, ok, job.slots if ok else None, job.kid)
        except Exception:  # noqa: BLE001, S110 - the master is gone
            pass
        with self._lock:
            self._park_done.append((job.kid, ok))
            self._parks_open -= 1
            s = self._stats
            s.parks += 1
            s.park_failed += int(not ok)
            s.park_blocks += int(job.slots.size) if ok else 0
            s.park_bytes += job.nbytes
            s.park_wait_s += job.wait_s
            s.park_wait_max = max(s.park_wait_max, job.wait_s)
            s.park_s += job.copy_s
            s.park_max = max(s.park_max, job.copy_s)

    def _send_room(self, link) -> None:
        """Tell the master how much room this GPU has, and how much of it the rank lends. A rank that lends looks
        at every poll and reports when the room changed; any other rank looks once in a while."""
        now = time.monotonic()
        if not self.lend and now - self._room_asked_at < ROOM_EVERY_S:
            return
        self._room_asked_at = now
        room = self.room_report(now)
        if room is not None:
            link.room(*room)

    # ------------------------------------------------- taking blocks (ctx)
    def acquire(self, keys):
        """Ask the master where the leading blocks of `keys` are. Returns a Grant, or None. Executor thread."""
        link = self.link
        if (
            not self.managed
            or link is None
            or link.closed
            or not keys
            or (self.check and self._views is None)
        ):
            return None
        t0 = time.monotonic()
        try:
            lease, n, src, kind, slot, lease_s, sums = link.call(
                "m_acquire",
                timeout=self.acquire_timeout,
                rank=link.rank,
                keys=keys,
                require_sums=self.check,
            )
        except Exception as e:  # noqa: BLE001 - a miss; a lease the master may have made ends by itself
            logger.warning(f"KV pool: acquire failed ({e!r}); treated as a miss")
            return None
        dt = time.monotonic() - t0
        s = self._stats
        s.acquires += 1
        s.acquire_blocks += int(n)
        s.acquire_s += dt
        s.acquire_max = max(s.acquire_max, dt)
        if not n:
            return None
        grant = Grant(lease, int(n), src, kind, slot, t0 + lease_s, sums)
        if self.check and (sums is None or len(sums) != n):
            # Older masters can return an unchecked lease. Recompute its prefix.
            self.release_grant(grant)
            return None
        return grant

    def release_grant(self, grant) -> None:
        """A grant that will not be read after all."""
        if grant is not None and not grant.started:
            grant.started = True
            link = self.link
            if link is not None:
                link.read_done(grant.lease)

    def start_load(self, request_id: int, grant, dst_slots, ready=None) -> None:
        """The request's slots exist: copy the granted blocks into them, off this thread. Executor thread."""
        if len(dst_slots) == 0:
            # The runtime discarded the offer but still parks the request for completion.
            self.release_grant(grant)
            with self._lock:
                self._load_done[request_id] = False
            return
        grant.started = True
        if ready is None:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream())
        with self._lock:
            self._load_pending.add(request_id)
            self._loads_waiting += 1
        self._put_load(
            _LOAD, (request_id, grant, np.asarray(dst_slots, np.int64), ready, time.monotonic())
        )

    def _put_load(self, order, job) -> None:
        self._load_q.put((order, next(self._load_seq), job))

    def fail_load(self, request_id: int, grant) -> None:
        """The engine parked the request but its blocks cannot be loaded: report the load as failed."""
        self.release_grant(grant)
        with self._lock:
            self._load_done[request_id] = True

    def load_finished(self, started_ids):
        """Requests whose blocks have arrived (or failed to), among the ones the engine parked."""
        with self._lock:
            self._load_announced.update(started_ids)
            out = []
            for rid in list(self._load_announced):
                if rid in self._load_done:
                    failed = self._load_done.pop(rid)
                elif rid in self._load_pending:
                    continue
                else:
                    # parked by the engine but never given to the pool: nothing will arrive
                    failed = True
                self._load_announced.discard(rid)
                if failed:
                    self._load_failed.add(rid)
                out.append(rid)
        return out

    def take_failed_loads(self):
        with self._lock:
            out, self._load_failed = self._load_failed, set()
        return out

    def refuse_loads(self, request_id: int) -> None:
        """The request's load failed and the engine recomputes its prefix: offer it no load until it ends."""
        with self._lock:
            self._refused[request_id] = None
            while len(self._refused) > _REFUSED_MAX:
                self._refused.popitem(last=False)
            self._stats.load_recomputed += 1
            self._recomputed_total += 1

    def loads_refused(self, request_id: int) -> bool:
        return request_id in self._refused

    def forget_refusal(self, request_id: int) -> None:
        with self._lock:
            self._refused.pop(request_id, None)

    def _load_peers(self) -> int:
        """Load the transfer agents of ranks this rank does not know yet. Returns how many were new."""
        new = 0
        with self._peer_lock:
            for r, v in self.link.peers(skip=list(self._peers)).items():
                info = v.get("info")
                if info is None or r in self._peers:
                    continue
                if r != self.link.rank:
                    self.mover.add_peer(info["agent"], info["desc"])
                self._peers[r] = (info["gpu"], info["host"])
                new += 1
        return new

    def _peer(self, rank: int, kind: int):
        """Layout of another rank's GPU or host memory."""
        got = self._peers.get(rank)
        if got is None:
            self._load_peers()
            got = self._peers[rank]
        layout = got[0] if kind == ON_GPU else got[1]
        if layout is None:
            raise RuntimeError(f"rank {rank} has no such memory")
        return layout

    def _copier(self):
        c = getattr(self._tls, "copier", None)
        if c is None:
            c = self._tls.copier = LocalCopier()
        return c

    def _read(self, grant, dst) -> int:
        n = min(grant.n, dst.size)
        src, kind, slot = grant.src[:n], grant.kind[:n], grant.slot[:n]
        total = 0
        me = self.link.rank
        part = dict(gpu=[0, 0.0], host=[0, 0.0], self=[0, 0.0])
        info = {}
        for r in np.unique(src).tolist():
            for k in (ON_GPU, ON_HOST):
                idx = np.flatnonzero((src == r) & (kind == k))
                if not idx.size:
                    continue
                layout = self._peer(r, k)
                t0 = time.monotonic()
                if r == me:
                    nbytes = self._copier().copy(self.gpu, dst[idx], layout, slot[idx])
                    where = "self"
                else:
                    nbytes = self.mover.move(READ, self.gpu, dst[idx], layout, slot[idx], info=info)
                    where = "gpu" if k == ON_GPU else "host"
                part[where][0] += nbytes
                part[where][1] += time.monotonic() - t0
                total += nbytes
        with self._lock:
            s = self._stats
            s.from_gpu_bytes += part["gpu"][0]
            s.from_gpu_s += part["gpu"][1]
            s.from_host_bytes += part["host"][0]
            s.from_host_s += part["host"][1]
            s.from_self_bytes += part["self"][0]
            s.from_self_s += part["self"][1]
            s.first_touch += info.get("first_touch", 0)
            s.import_wait_s += info.get("import_wait_s", 0.0)
        return total

    def _drain_loads(self) -> None:
        torch.cuda.set_device(self._device)
        while True:
            job = self._load_q.get()[2]
            if job is None:
                return
            if type(job) is _ParkJob:
                self._park_step(job)
                continue
            with self._lock:
                self._loads_waiting -= 1
            rid, grant, dst, ready, queued_at = job
            failed, nbytes = False, 0
            t0 = time.monotonic()
            try:
                # a write from the network into a GPU slot is ordered by no stream: wait for the slot's previous user
                ready.synchronize()
                t0 = time.monotonic()
                if t0 > grant.deadline - _LEASE_MARGIN_S:
                    raise RuntimeError("the read lease is too old")
                nbytes = self._read(grant, dst)
                if time.monotonic() >= grant.deadline:
                    raise RuntimeError("the read lease expired during transfer")
                if self.check:
                    self._verify(rid, grant, dst)
            except Exception as e:  # noqa: BLE001 - the executor propagates the load failure
                failed = True
                logger.warning(f"KV pool: load for request {rid} failed ({e!r})")
            finally:
                t1 = time.monotonic()
                try:
                    self.link.read_done(grant.lease)
                except Exception:  # noqa: BLE001, S110 - the lease ends by itself
                    pass
                with self._lock:
                    self._load_pending.discard(rid)
                    self._load_done[rid] = failed
                    s = self._stats
                    s.loads += 1
                    s.load_failed += int(failed)
                    s.load_bytes += nbytes
                    if self.check and nbytes:
                        s.loaded_for_check += min(grant.n, dst.size)
                    s.wait_s += t0 - queued_at
                    s.wait_max = max(s.wait_max, t0 - queued_at)
                    s.read_s += t1 - t0
                    s.read_max = max(s.read_max, t1 - t0)

    # ------------------------------------------------------------ check mode
    def _make_views(self):
        """This GPU's KV memory as 64-bit words, one row per slot and region, and the weight of each word."""

        class Raw:
            pass

        dev = f"cuda:{self._device}"
        views = []
        for i, (base, stride, size) in enumerate(self.gpu.regions):
            if base % 8 or stride % 8 or size % 8:
                logger.warning(
                    "KV pool: check mode is off, a block region is not a whole number of 64-bit words"
                )
                return None
            raw = Raw()
            raw.__cuda_array_interface__ = dict(
                shape=(self.gpu.nslots, stride // 8),
                typestr="<i8",
                data=(int(base), False),
                version=2,
            )
            words = size // 8
            weights = torch.arange(words, dtype=torch.int64, device=dev) * _CHECK_MIX + (2 * i + 1)
            views.append((torch.as_tensor(raw, device=dev), words, weights))
        return views

    def _block_sums(self, slots) -> np.ndarray:
        """One 64-bit checksum per block, over the bytes this GPU has in these slots now. Any thread: the work runs
        on a stream of the calling thread, and only that stream is waited for."""
        t0 = time.monotonic()
        stream = getattr(self._tls, "check_stream", None)
        if stream is None:
            stream = self._tls.check_stream = torch.cuda.Stream(device=self._device)
        slots = np.asarray(slots, np.int64)
        # a block without a slot gets 0; an index outside the memory must never reach the GPU
        valid = (slots >= 0) & (slots < self.gpu.nslots)
        sums = np.zeros(slots.size, np.uint64)
        with torch.cuda.stream(stream):
            idx = torch.as_tensor(slots[valid], device=f"cuda:{self._device}")
            out = torch.zeros(idx.numel(), dtype=torch.int64, device=idx.device)
            for a in range(0, idx.numel(), _CHECK_CHUNK):
                part = idx[a : a + _CHECK_CHUNK]
                acc = torch.zeros(part.numel(), dtype=torch.int64, device=idx.device)
                for view, words, weights in self._views:
                    # index_select copies: the KV memory itself is only read
                    rows = torch.index_select(view, 0, part)[:, :words]
                    acc = acc * 1000003 + rows.mul_(weights).sum(dim=1)
                out[a : a + _CHECK_CHUNK] = acc
            sums[valid] = out.cpu().numpy().view(np.uint64)
        with self._lock:
            self._stats.summed += int(sums.size)
            self._stats.sum_s += time.monotonic() - t0
        return sums

    def _sums_or_none(self, slots):
        """Checksums of blocks this rank wrote, for the master; None when check mode is off."""
        if self._views is None:
            return None
        try:
            return self._block_sums(slots)
        except Exception as e:  # noqa: BLE001 - check mode must not take the server down
            self._views = None
            logger.warning(f"KV pool: check mode is off from here, a checksum failed ({e!r})")
            return None

    def _verify(self, rid, grant, dst) -> None:
        """The blocks that arrived must be the bytes their writer reported. Raises if one is not."""
        n = min(grant.n, int(dst.size))
        if self._views is None or grant.sums is None or len(grant.sums) < n:
            raise RuntimeError(f"missing checksum coverage for {n} loaded blocks of request {rid}")
        want = np.asarray(grant.sums[:n], np.uint64)
        got = self._block_sums(dst[:n])
        if got.shape != want.shape:
            raise RuntimeError(f"incomplete checksum result for request {rid}")
        bad = np.flatnonzero(got != want)
        with self._lock:
            self._stats.checked += n
            self._stats.mismatch += int(bad.size)
        self.link.checked(n - int(bad.size), int(bad.size))
        if bad.size:
            where = ", ".join(
                f"block {j}: rank {int(grant.src[j])} {'GPU' if grant.kind[j] == ON_GPU else 'host'} slot "
                f"{int(grant.slot[j])} -> slot {int(dst[j])}"
                for j in bad[:8].tolist()
            )
            logger.error(
                f"KV pool CHECK MISMATCH: request {rid}, {bad.size} of {n} loaded blocks differ from what "
                f"their writer reported ({where})"
            )
            raise RuntimeError(f"{bad.size} of {n} loaded blocks failed the check")

    # ------------------------------------------- pushing blocks to host memory
    def _drain_pushes(self) -> None:
        torch.cuda.set_device(self._device)
        while True:
            job = self._push_q.get()
            if job is None:
                return
            tid, parts = job
            ok, nbytes = True, 0
            t0 = time.monotonic()
            try:
                for r, gpu_slots, host_slots in parts:
                    nbytes += self.mover.move(
                        WRITE, self.gpu, gpu_slots, self._peer(r, ON_HOST), host_slots
                    )
            except Exception as e:  # noqa: BLE001 - the blocks are lost to the pool, nothing else
                ok = False
                logger.warning(f"KV pool: push {tid} failed ({e!r})")
            try:
                self.link.pushed(tid, ok)
            except Exception:  # noqa: BLE001, S110 - the master is gone
                pass
            dt = time.monotonic() - t0
            with self._lock:
                s = self._stats
                s.pushes += 1
                s.push_failed += int(not ok)
                s.push_bytes += nbytes
                s.push_s += dt
                s.push_max = max(s.push_max, dt)

    # ------------------------------------------------------------------ misc
    def _maybe_log(self, every: float = 30.0) -> None:
        now = time.monotonic()
        if now - self._stats_at < every:
            return
        self._stats_at = now
        with self._lock:
            s, self._stats = self._stats, _Stats()
            parked = len(self._load_pending)
            parks_open = self._parks_open
        timers, self._timers = self._timers, {}
        if self._awaiting:
            # a question the master never answered: the request ends without a keeper
            for ref in [r for r, got in self._awaiting.items() if now - got[2] > 10.0]:
                cache = self._awaiting.pop(ref)[3]
                if cache is not None:
                    cache.close()
        ms = lambda total, n: 1000.0 * total / max(n, 1)  # noqa: E731
        logger.info(
            f"KV pool stats: {self.summary()} reports_waiting={len(self._reports)} awaiting={len(self._awaiting)} | "
            f"acquire n={s.acquires} blocks={s.acquire_blocks} ms mean={ms(s.acquire_s, s.acquires):.2f} "
            f"max={1000 * s.acquire_max:.1f} | loads n={s.loads} failed={s.load_failed} "
            f"recomputed={s.load_recomputed} (total {self._recomputed_total}) "
            f"gib={s.load_bytes / 2**30:.2f} wait_ms mean={ms(s.wait_s, s.loads):.1f} max={1000 * s.wait_max:.1f} "
            f"read_ms mean={ms(s.read_s, s.loads):.1f} max={1000 * s.read_max:.1f} parked={parked} | "
            f"from gpu gib={s.from_gpu_bytes / 2**30:.2f} s={s.from_gpu_s:.1f} first_touch={s.first_touch} "
            f"import_wait_s={s.import_wait_s:.1f} host gib={s.from_host_bytes / 2**30:.2f} s={s.from_host_s:.1f} "
            f"self gib={s.from_self_bytes / 2**30:.2f} s={s.from_self_s:.1f} | "
            f"pushes n={s.pushes} failed={s.push_failed} gib={s.push_bytes / 2**30:.2f} "
            f"ms mean={ms(s.push_s, s.pushes):.1f} max={1000 * s.push_max:.1f} | "
            f"parks n={s.parks} failed={s.park_failed} blocks={s.park_blocks} gib={s.park_bytes / 2**30:.2f} "
            f"wait_ms mean={ms(s.park_wait_s, s.parks):.1f} max={1000 * s.park_wait_max:.1f} "
            f"copy_ms mean={ms(s.park_s, s.parks):.1f} max={1000 * s.park_max:.1f} open={parks_open}"
            + (
                f" | check summed={s.summed} sum_ms={1000 * s.sum_s:.0f} checked={s.checked} "
                f"mismatch={s.mismatch} loaded={s.loaded_for_check}"
                if self.check
                else ""
            )
            + " | executor thread, calls/total ms/longest ms: "
            + ", ".join(
                f"{name} {row[0]}/{1000 * row[1]:.1f}/{1000 * row[2]:.1f}"
                for name, row in sorted(timers.items())
            )
        )

    def shutdown(self) -> None:
        """Called once, before the page manager shuts down: close every keeper, stop the threads, leave the master."""
        try:
            logger.info(f"KV pool on this rank at shutdown: {self.summary()}")
        except Exception as e:  # noqa: BLE001 - statistics only
            logger.info(f"KV pool on this rank at shutdown ({e!r})")
        self.managed = False
        self._stopping = True
        for _ in self._threads:
            self._put_load(_STOP, None)
        self._push_q.put(None)
        if self._parks_open:
            # a park copy writes into a keeper's slots: it ends at its next piece, before the keepers are closed
            end = time.monotonic() + 5.0
            for t in self._threads:
                t.join(max(0.0, end - time.monotonic()))
        try:
            self.close_all()
            for got in self._awaiting.values():
                if got[3] is not None:
                    got[3].close()
            self._awaiting.clear()
        except Exception as e:  # noqa: BLE001 - the page manager is going away anyway
            logger.warning(f"KV pool: closing keepers at shutdown failed ({e!r})")
        link, self.link = self.link, None
        if link is not None:
            try:
                link.close()
            except Exception:  # noqa: BLE001, S110 - shutting down
                pass
        global _LOCAL
        if _LOCAL is self:
            _LOCAL = None

    def _close_keeper(self, keeper_id, cache) -> None:
        with self.timed("keeper_close"):
            cache.close()
            self.manager.impl.clear_stats_excluded(keeper_id)

    def need_more(self, blocks: int) -> None:
        """An admission is short of this many free slots, beyond what is free now."""
        total, avail = self._pool_stat()
        self.need(avail + int(blocks), total=total)

    def _gpu_reserved(self) -> int:
        """Free slots that admitted requests will still allocate: they are not lent. Executor thread."""
        reserved = getattr(self.manager, "kv_pool_reserved_slots", None)
        return int(reserved()) if reserved is not None else 0

    def _pool_stat(self):
        total, avail = 0, None
        for stat in self.manager.pool_group_statistics():
            total = max(total, int(stat.total))
            a = int(stat.available)
            avail = a if avail is None else min(avail, a)
        return total, (avail or 0)

    def _gpu_slots(self) -> int:
        if not self._total:
            self._total = self._pool_stat()[0]
        return self._total

    def _gpu_free_share(self) -> float:
        """Share of this GPU's slots that a new allocation can take: free, or let go."""
        total, avail = self._pool_stat()
        return avail / total if total else 1.0
