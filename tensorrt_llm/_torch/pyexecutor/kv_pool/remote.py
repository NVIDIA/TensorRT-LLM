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
"""The copy-engine data plane of an engine process: every machine's arena mapped here, batched
copies with an event per batch, and the source token buckets.

- `RemoteArenas`: the arenas of the other machines, imported by FABRIC handle (the exports the directory hands out)
  on a background thread as they arrive, next to this machine's own (imported from the mover by POSIX FD,
  `set_local`); and the device arenas (ranks' spare HBM, arena.CuMemDeviceArena) of every machine, this one
  included, by FABRIC too, but the one this process owns (`add_owned`). `address(grains)` resolves a grain run of
  any arena by (machine, location). An arena not imported yet raises `NotReady`: "not yet" is never "absent" (I5) --
  the caller waits, bounded and counted. With IMPORT_AT_START_ENV (off by default) an engine imports at its pool's
  start instead, on its own thread, before it serves: it waits (bounded) for that many machines' arenas, checks the
  machine's GPU mappings against the pool's share of MACHINE_MAPPINGS (refused before anything is mapped), maps them
  all, and seals -- an export offered later is never imported (`late`): serving never maps.
- `BatchCopier`: the copy engine on one stream through l1_peer's `CopyEngine` (fabric.py:534: one
  cudaMemcpyBatchAsync per batch, every source read when the stream reaches its copy; an engine that declares
  `takes_arrays` gets each batch's int64 arrays as they are, no Python object per copy), in batches of at least
  `MIN_BATCH_PAGES` pages, an event recorded after each batch. A `Ticket` is done once every copy of its `submit`
  ran. I3 lives here: nothing about the bytes may be said or reused before the copies that read or write them ran --
  `wait(ticket)` / `then=` gate the messages (`load_done`, `copied`, the mover's tasks), `guard(range)` waits for
  every queued copy reading or writing a range before the CPU touches it, `RegionPool` frees a reusable host region
  only through `guard`, and an error part way through a submit drains the stream before it raises (phase 1's staging
  reuse) -- a drain nothing shows done (the stream takes no event and the engine cannot
  synchronize it) completes nothing: every open batch, the failed one too, stays open (I11).
- `SourceLimits`: one token bucket per source forwarding card (`CARD_BPS`, 25 GB/s) and one per source machine
  (`MACHINE_BPS`, 60 GB/s), each times `share`, this process's part of a source's budget; copies of this machine's
  own host arena are not limited (I9: a load is paced by its sources only, never per step). A device arena's reads
  cross its GPU's NVLink, so they take that GPU's card bucket even on this machine (ctx DEP4 pool reads: +0.14% at
  25 GB/s). A submit's bytes reserve
  their source's buckets batch by batch, and at most `max_inflight` batches are queued on the stream, so the pacing
  holds on the wire, not just at issue. No write crosses machines (the writer's own arena only), so the
  buckets pace reads.
- `DeviceGuard`: the GPU a CudaEvents and its BatchCopier belong to, for every thread that calls them. The engine
  thread makes them, so its current device -- the rank's GPU -- is theirs (or a `device` given). A pool thread (save
  completer, loader, directory link, a copy thread) starts on device 0: its first runtime call there would make a
  primary context on another rank's GPU, or fail for its memory (a gen copy thread's first
  cudaEventCreateWithFlags ran out of memory on GPU 0, then 709s and 719). So every CudaEvents call and every submit
  binds the calling thread first: once a thread, cudaGetDevice and, on another device, cudaSetDevice (counted as
  `thread_binds` with the events' counts, on the stats lines; logged once a thread); after that one thread-local
  read, no runtime call. The pool's other threads with CUDA calls bind already: RemoteArenas' import thread through
  arena.import_export (CuMemDriver.use: its GPU's primary context made current before the first import), the
  worker's loader threads (set_device), gen's NIXL registration thread (its on_thread); the mover's threads make no
  runtime call (its arena's cuMem calls, the early watchdog's give-backs included, need no context).
- `page_copies` / `plan_copies`: the copies of a page between its device regions and its grain runs (a region may
  straddle two runs when the free list is fragmented).
- `slot_numa` / `check_slot`: a rank's NUMA node by its machine's arena export (what its hello names), and the same
  checked against its GPU before its pool starts (`SlotMismatch`: the engine refuses to start the pool).
CUDA (the runtime's events, l1_peer's CopyEngine) is imported lazily, when no stand-in is given.
"""

import json
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .arena import (
    ArenaError,
    CuMemDeviceArena,
    CuMemDriver,
    HostArena,
    clip_pieces,
    import_export,
    is_device_location,
    pair_pieces,
)
from .protocol import GRAIN_BYTES, Grains

__all__ = [
    "BatchCopier",
    "CARD_BPS",
    "CARD_BPS_ENV",
    "CudaEvents",
    "DeviceGuard",
    "MACHINE_BPS",
    "MACHINE_BPS_ENV",
    "MIN_BATCH_PAGES",
    "NotReady",
    "RegionPool",
    "RemoteArenas",
    "SlotMismatch",
    "SourceLimits",
    "Ticket",
    "TokenBucket",
    "bps_from_env",
    "check_slot",
    "cuda_uuid",
    "fabric_of",
    "forwarding_cards",
    "page_copies",
    "plan_copies",
    "slot_numa",
    "source_bps",
]

CARD_BPS = 25e9
MACHINE_BPS = 60e9
#: The source budgets in bytes per second (e.g. 48e9; unset or empty: CARD_BPS, MACHINE_BPS): one source forwarding
#: card's and one source machine's, each before the reader's share (`SourceLimits` share; a context rank's is 1 / its
#: machine's ranks, ctx_side.start_pool). A load's copies go by source one submit after another, each at its card's
#: budget, so one load reads at most CARD_BPS times the share; loads in flight at once on other cards add up to the
#: machine's. Copies of this machine's own host arena are never limited.
CARD_BPS_ENV = "TRTLLM_KV_POOL_CARD_BPS"
MACHINE_BPS_ENV = "TRTLLM_KV_POOL_MACHINE_BPS"
#: The switch (off by default): the host arenas -- machines, this one included -- an engine imports at its pool's
#: start, before it serves, and nothing after (`RemoteArenas.import_at_start`); and how long it waits for their
#: exports at most (the movers make their arenas once their engines attached: the slowest machine's reclaim and
#: creation). Past it the pool does not start: never a half-mapped pool, never a map while serving.
#: The count is the job's machine count, and nothing here can derive it: an engine sees the arenas offered so far
#: (the directory learns a machine when its mover says hello, and the movers start with their engines), never how
#: many are still to come -- that is what the count waits for. So it has no default value: the launcher, which lays
#: out the job's machines, sets it (prefill nodes + decode nodes).
IMPORT_AT_START_ENV = "TRTLLM_KV_POOL_IMPORT_AT_START"
IMPORT_WAIT_S_ENV = "TRTLLM_KV_POOL_IMPORT_WAIT_S"
IMPORT_WAIT_S = 1800.0
#: While it waits for the arenas at the start, an engine says how many are offered every this many seconds.
IMPORT_WAIT_SAY_S = 60.0
#: One machine's GPU mappings at most (2^19: every process's, the hand-off's cuda_ipc imports
#: included); the pool's own imports take half of it at most, estimated at the start for every engine of the machine
#: (each imports the same arenas) and refused before anything is mapped.
MACHINE_MAPPINGS = 1 << 19
POOL_MAPPING_SHARE = 0.5
MIN_BATCH_PAGES = 32
#: (machine, forwarding card) of host memory on another machine; (machine, GPU, "hbm") of a device arena on any
#: machine; None: this machine's host arena (not paced).
Source = Optional[Tuple]


class NotReady(ArenaError):
    """A machine's arena is not imported (yet): wait for it, never answer "not there" (I5)."""


# ---------------------------------------------------------------------------------------------------------------
# every machine's arena


def _identity(export: dict) -> str:
    """What makes two exports of a machine the same arena (the FDs are per process and do not count)."""
    numa = {
        k: [r.get("fabric") if isinstance(r, dict) else r for r in rows]
        for k, rows in export.get("numa", {}).items()
    }
    return json.dumps(
        [export.get("kind"), export.get("pid"), export.get("segment_bytes"), numa], sort_keys=True
    )


def arena_id(export: dict, default_machine: str = "") -> str:
    """The key of an arena export: its machine for a machine's host arena (the mover's), "<machine>/gpu<device>" for a
    device arena (a rank's HBM)."""
    machine = str(export.get("machine") or default_machine)
    if export.get("kind") == CuMemDeviceArena.kind:
        return f"{machine}/gpu{int(export['device'])}"
    return machine


class RemoteArenas:
    """The arenas of every machine of the pool as this process maps them: per machine its host arena (the mover's)
    and any device arenas (ranks' HBM, on any machine, this one included). Built and fed on any thread; the background
    thread imports; loader / pre-copy threads only resolve addresses. Keys are `arena_id`s; grains find their arena by
    (machine, location)."""

    def __init__(
        self,
        machine: str,
        *,
        device: Optional[int],
        importer: Optional[Callable[[dict], HostArena]] = None,
        start: bool = True,
        retries: int = 3,
        backoff_s: float = 0.2,
        sleep: Callable = time.sleep,
    ):
        self.machine = str(machine)
        self.device = device
        self._importer = importer if importer is not None else self._import_fabric
        self._retries, self._backoff_s, self._sleep = max(1, int(retries)), float(backoff_s), sleep
        self._cv = threading.Condition()
        self._arenas: Dict[str, HostArena] = {}
        self._where: Dict[
            Tuple[str, int], str
        ] = {}  # (machine, location) -> arena id, known from the offer
        self._offered: Dict[str, dict] = {}
        self._kept: set = (
            set()
        )  # ids this process holds itself (set_local, add_owned): not closed here
        self._queue: Deque[str] = deque()
        self.failed: Dict[str, str] = {}
        self.import_s: Dict[str, float] = {}
        self.import_cost: Dict[
            str, dict
        ] = {}  # arena id -> its import's segments, bytes and seconds per phase
        self.sealed = (
            False  # imported at the start: an export offered from now on is never imported
        )
        self.late: Dict[
            str, dict
        ] = {}  # exports offered after the seal (counted; their grains never resolve here)
        self._closed = False
        self._thread = threading.Thread(target=self._loop, name="kvpool-remote-import", daemon=True)
        if start:
            self._thread.start()

    def _import_fabric(self, export: dict) -> HostArena:
        return import_export(export, handle="fabric", device=self.device)

    def _register(self, key: str, arena: HostArena) -> None:
        """Under self._cv: `arena` serves every location it maps."""
        self._arenas[key] = arena
        for location in arena.numa_nodes:
            self._where[(arena.machine, int(location))] = key

    def set_local(self, arena: HostArena) -> None:
        """This machine's host arena (the mover's, imported by POSIX FD)."""
        if arena.machine != self.machine:
            raise ArenaError(
                f"the local arena is {arena.machine}'s, this process is on {self.machine}"
            )
        with self._cv:
            self._register(self.machine, arena)
            self._kept.add(self.machine)
            self._cv.notify_all()

    def add_owned(self, arena: HostArena) -> None:
        """A device arena this process allocated itself (its rank's spare HBM): resolved here without an import."""
        key = arena_id(arena.export())
        with self._cv:
            self._register(key, arena)
            self._kept.add(key)
            self._offered.setdefault(key, arena.export())
            self._cv.notify_all()

    def offer(self, exports: Mapping[str, dict]) -> int:
        """Queue every arena export not seen yet: other machines' host arenas, every device arena but this process's
        own (keys: machine names or `arena_id`s; each export names its machine). This machine's host arena is
        skipped (`set_local`). An arena no copy engine of another machine can reach (anon, mooncake) is recorded in
        `failed`; so is a second, different export of an arena (its owner restarted: the run is void). Returns how
        many were queued."""
        queued = 0
        with self._cv:
            for key, export in exports.items():
                if not export:
                    continue
                key = arena_id(export, str(key))
                device = export.get("kind") == CuMemDeviceArena.kind
                machine = str(export.get("machine") or key)
                if key == self.machine or key in self._kept:
                    continue
                seen = self._offered.get(key)
                if seen is not None:
                    if _identity(seen) != _identity(export):
                        self.failed[key] = (
                            f"a second export (pid {export.get('pid')} after {seen.get('pid')}): "
                            f"its {'rank' if device else 'mover'} restarted"
                        )
                    continue
                self._offered[key] = export
                for location in export.get("numa", {}):
                    self._where.setdefault((machine, int(location)), key)
                if self.sealed:  # serving never maps: imported at the start or never
                    self.late[key] = export
                    self.failed[key] = (
                        "offered after the pool started (imported at the start only, "
                        f"{IMPORT_AT_START_ENV}): never mapped here"
                    )
                    continue
                if export.get("kind") not in ("cumem", CuMemDeviceArena.kind):
                    self.failed[key] = (
                        f"its arena is {export.get('kind')!r}: no copy engine of another machine "
                        "reaches it (the network path is not in M1)"
                    )
                    continue
                self._queue.append(key)
                queued += 1
            self._cv.notify_all()
        return queued

    def import_pending(self) -> int:
        """Import every queued export on the calling thread (what the background thread runs); returns how many."""
        done = 0
        while True:
            with self._cv:
                if self._closed or not self._queue:
                    return done
                key = self._queue.popleft()
                export = self._offered[key]
            started, arena, error = time.perf_counter(), None, ""
            for attempt in range(self._retries):
                try:
                    arena = self._importer(export)
                    break
                except Exception as exc:  # noqa: BLE001 - counted and retried, then recorded: never "absent"
                    error = f"{type(exc).__name__}: {exc}"
                    if attempt + 1 < self._retries:
                        self._sleep(self._backoff_s * (1 << attempt))
            with self._cv:
                if arena is not None and self._closed:
                    arena.close()
                elif arena is not None:
                    self._register(key, arena)
                    self.import_s[key] = time.perf_counter() - started
                    cost = getattr(arena, "import_cost", None)
                    self.import_cost[key] = dict(
                        cost or {}, wall_s=self.import_s[key], attempts=attempt + 1
                    )
                else:
                    self.failed[key] = error
                self._cv.notify_all()
            done += 1

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self._closed and not self._queue:
                    self._cv.wait()
                if self._closed:
                    return
            self.import_pending()

    def import_at_start(
        self,
        expect: int,
        *,
        timeout_s: float = IMPORT_WAIT_S,
        slots: int = 1,
        local_segments: int = 0,
        limit: Optional[int] = None,
        say_s: float = IMPORT_WAIT_SAY_S,
        memory: Optional[Callable[[], dict]] = None,
    ) -> dict:
        """IMPORT_AT_START_ENV: every arena this engine will read, imported on the calling thread before it serves.
        Waits (at most `timeout_s`) until `expect` host arenas -- this machine's own included -- are offered; checks
        this machine's GPU mappings -- this engine's segments to import plus `local_segments` (its own machine's
        arena), times `slots`, the machine's engines, each importing the same -- against `limit` (the pool's share of
        MACHINE_MAPPINGS): over it, refused before anything is mapped; imports them all (and any device arena
        offered by then); then seals: an export offered later is never imported (`late`). Raises ArenaError on a
        timeout, over the limit, or an import that failed: the pool does not start. Returns the summary: per arena its
        import's segments, GiB and seconds (import, map, set-access), the totals, the mappings and the limit, how long
        it waited (`wait_s`), and this machine's and this process's memory before and after the imports (`host`:
        host_memory_now, or `memory`; every NUMA node's MemFree, VmRSS, VmPTE -- what the imports cost the host). While
        it waits it says, every `say_s`, how many arenas are offered (stderr)."""
        limit = int(MACHINE_MAPPINGS * POOL_MAPPING_SHARE) if limit is None else int(limit)
        started_wait = time.monotonic()
        deadline = started_wait + float(timeout_s)
        said = started_wait
        with self._cv:
            while True:
                hosts = {
                    k for k, e in self._offered.items() if e.get("kind") != CuMemDeviceArena.kind
                }
                hosts |= {self.machine} & set(self._arenas)
                if len(hosts) >= int(expect):
                    break
                now = time.monotonic()
                left = deadline - now
                if left <= 0:
                    raise ArenaError(
                        f"{len(hosts)} of the {expect} host arenas ({IMPORT_AT_START_ENV}) offered in "
                        f"{timeout_s:g} s ({sorted(hosts)}): the pool does not start"
                    )
                if now - said >= float(say_s):
                    said = now
                    print(
                        f"[kv-pool remote] {self.machine}: waiting for the host arenas at the start "
                        f"({IMPORT_AT_START_ENV}): {len(hosts)} of {expect} offered after {now - started_wait:.0f} s "
                        f"({sorted(hosts)}), at most {left:.0f} s more",
                        file=sys.stderr,
                        flush=True,
                    )
                self._cv.wait(max(0.01, min(left, 1.0, float(say_s) - (now - said))))
            pending = list(self._queue)
            segments = sum(
                len(rows) for k in pending for rows in (self._offered[k].get("numa") or {}).values()
            )
        mine = segments + int(local_segments)
        machine_mappings = mine * max(1, int(slots))
        if machine_mappings > limit:
            raise ArenaError(
                f"{len(pending)} arenas to import: {mine} GPU mappings in this engine ({segments} + "
                f"{local_segments} of its own machine's), {machine_mappings} for the machine's {slots} "
                f"engines, over the pool's {limit} ({POOL_MAPPING_SHARE:g} of {MACHINE_MAPPINGS}): "
                "nothing mapped, the pool does not start"
            )
        waited = time.monotonic() - started_wait
        memory = memory or host_memory_now
        host_before = memory()
        started = time.perf_counter()
        self.import_pending()
        wall = time.perf_counter() - started
        host_after = memory()
        with self._cv:
            failed = {k: self.failed[k] for k in pending if k in self.failed}
            self.sealed = True
            self._cv.notify_all()
        if failed:
            raise ArenaError(
                f"imports at the pool's start failed: {failed}: the pool does not start"
            )
        costs = {k: dict(self.import_cost.get(k) or {}) for k in pending}
        total = {
            f: sum(float(c.get(f) or 0.0) for c in costs.values())
            for f in ("segments", "bytes", "import_s", "map_s", "access_s", "reserve_s")
        }
        n = max(1.0, total["segments"])
        return {
            "arenas": len(pending),
            "segments": int(total["segments"]),
            "gib": round(total["bytes"] / (1 << 30), 1),
            "wall_s": round(wall, 3),
            "import_ms_per_segment": round(1e3 * total["import_s"] / n, 3),
            "map_ms_per_segment": round(1e3 * total["map_s"] / n, 3),
            "access_s": round(total["access_s"], 4),
            "reserve_s": round(total["reserve_s"], 4),
            "mappings": mine,
            "machine_mappings": machine_mappings,
            "limit": limit,
            "slots": int(slots),
            "wait_s": round(waited, 3),
            "host": host_memory_delta(host_before, host_after),
            "per_arena": {
                k: {f: (round(v, 4) if isinstance(v, float) else v) for f, v in c.items()}
                for k, c in costs.items()
            },
        }

    def wait(self, machines: Sequence[str], timeout: float) -> bool:
        """True once every arena offered for each machine (its host arena at least) is mapped; False at `timeout` or as
        soon as one of them failed."""
        deadline = time.monotonic() + float(timeout)
        with self._cv:
            while True:
                want = set(machines) | {
                    k
                    for k, e in self._offered.items()
                    if str(e.get("machine") or k) in set(machines)
                }
                if any(k in self.failed for k in want):
                    return False
                if all(k in self._arenas for k in want):
                    return True
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._cv.wait(left)

    def _get(self, key: str, what: str) -> HostArena:
        with self._cv:
            arena = self._arenas.get(key)
            if arena is not None:
                return arena
            if key in self.failed:
                raise ArenaError(f"{what} cannot be used here: {self.failed[key]}")
        raise NotReady(f"{what} is not imported yet")

    def arena(self, machine: str) -> HostArena:
        """A machine's host arena."""
        return self._get(str(machine), f"the arena of {machine}")

    def arena_at(self, machine: str, location: int) -> HostArena:
        """The arena that holds (machine, location): a host NUMA node or a device location."""
        with self._cv:
            key = self._where.get((str(machine), int(location)), str(machine))
        return self._get(key, f"the arena of {machine} at location {location}")

    def address(self, grains: Grains) -> int:
        return self.arena_at(grains.machine, grains.numa).address(grains)

    def spans(self, runs: Sequence[Grains]) -> List[Tuple[int, int]]:
        """(address, bytes) of each run, in order (a page may take several runs, on any machine)."""
        return [(self.address(g), g.count * GRAIN_BYTES) for g in runs]

    def source(self, grains: Grains) -> Source:
        """The token-bucket key of copies from / to the run: None for this machine's host arena; (machine,
        forwarding card) for another machine's; (machine, its GPU, "hbm") for a device arena on any machine -- its
        reads cross that GPU's NVLink even from this machine, so they are paced too."""
        arena = self.arena_at(grains.machine, grains.numa)
        card = arena.forward_device(grains.numa, grains.segment)
        if is_device_location(grains.numa):
            return grains.machine, card, "hbm"
        if grains.machine == self.machine:
            return None
        return grains.machine, card

    def describe(self) -> dict:
        with self._cv:
            return {
                "machine": self.machine,
                "mapped": sorted(self._arenas),
                "queued": list(self._queue),
                "failed": dict(self.failed),
                "import_s": {m: round(s, 4) for m, s in self.import_s.items()},
                "sealed": self.sealed,
                "late": sorted(self.late),
            }

    def close(self) -> None:
        """Stop importing and unmap the arenas this process imported (no copy may be in flight; the local host
        arena and the device arena it owns stay with their owners)."""
        with self._cv:
            self._closed = True
            arenas = [a for k, a in self._arenas.items() if k not in self._kept]
            self._arenas = {k: a for k, a in self._arenas.items() if k in self._kept}
            self._cv.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        for a in arenas:
            a.close()


#: nvmlGpuFabricState_t: the fabric manager registered this GPU in its NVLink domain
NVML_GPU_FABRIC_STATE_COMPLETED = 3


def cuda_uuid(device: int) -> Optional[str]:
    """ "GPU-<uuid>" of CUDA device `device` as this process numbers it (CUDA_VISIBLE_DEVICES applied), None without
    one (no CUDA, an older torch): what NVML is asked about -- its index may differ from CUDA's."""
    try:
        import torch

        return f"GPU-{torch.cuda.get_device_properties(int(device)).uuid}"
    except Exception:  # noqa: BLE001 - unknown
        return None


def fabric_of(gpu_uuid: Optional[str], nvml=None) -> Optional[Dict[str, Any]]:
    """The NVLink fabric domain of the GPU `gpu_uuid` ("GPU-...", cuda_uuid), as NVML has it
    (nvmlDeviceGetGpuFabricInfo): {"cluster": its clusterUuid in hex, "clique": its cliqueId} -- the GPUs of one NVL72
    rack share both. None when the UUID, NVML, the call or a completed registration is missing, or the cluster UUID is
    all zero: unknown, never guessed (the hello then names no fabric). `nvml`: a stand-in for the pynvml module."""
    if not gpu_uuid:
        return None
    try:
        mod = nvml if nvml is not None else __import__("pynvml")
        mod.nvmlInit()
        info = mod.nvmlDeviceGetGpuFabricInfo(mod.nvmlDeviceGetHandleByUUID(str(gpu_uuid)))
    except Exception:  # noqa: BLE001 - no NVML, an older driver, a GPU without a fabric: unknown
        return None
    cluster = bytes(bytearray(getattr(info, "clusterUuid", b"") or b""))
    if (
        getattr(info, "state", None) != NVML_GPU_FABRIC_STATE_COMPLETED
        or getattr(info, "status", 0)
        or not any(cluster)
    ):
        return None
    return {"cluster": cluster.hex(), "clique": int(getattr(info, "cliqueId", 0))}


def slot_numa(export: Mapping[str, Any], slot: int, slots: int) -> int:
    """The NUMA node of local slot `slot` (a rank's device index on its machine) of `slots`, from its machine's arena
    export, the same for context and generation ranks: the node of its rank areas when the export names them (a
    context machine); else the node whose segments the GPU forwards (the mover's devices_by_numa: a node's GPUs
    alternate as its segments' forwarding devices); else the carve-out's rule (slots spread evenly over the nodes in
    order)."""
    return _slot_numa(export, slot, slots)[0]


def _slot_numa(export: Mapping[str, Any], slot: int, slots: int) -> Tuple[int, str]:
    """slot_numa, and by which of its rules."""
    areas = (export.get("rank_areas") or {}).get(str(int(slot))) or {}
    for name in ("ring", "check"):
        for run in areas.get(name) or ():
            return int(run[0]), f"its slot's {name} area"
    numa = export.get("numa") or {}
    for node in sorted(numa, key=int):
        if any(
            int(row.get("forward", -1)) == int(slot)
            for row in numa[node] or ()
            if isinstance(row, Mapping)
        ):
            return int(node), "the segments it forwards"
    nodes = sorted(int(n) for n in numa)
    if not nodes:
        return 0, "an export without NUMA nodes"
    return nodes[
        int(slot) * len(nodes) // max(1, int(slots))
    ], f"slot {int(slot)} of {int(slots)} spread evenly"


class SlotMismatch(ArenaError):
    """This engine's GPU is not the one its machine's arena export takes it for (check_slot): its pool does not
    start."""


#: Why an engine's CUDA device index would not be the GPU its machine's export numbers it as.
SLOT_CAUSES = (
    "likely per-rank GPU binding (srun --gpus-per-task / --gpu-bind, a CUDA_VISIBLE_DEVICES of its own "
    "per rank) or another device order (a reordered CUDA_VISIBLE_DEVICES, CUDA_DEVICE_ORDER)"
)


def forwarding_cards(export: Mapping[str, Any]) -> List[int]:
    """The GPUs that forward an export's segments, sorted: a cuMem arena's rows' `forward`, a private arena's
    `forward` lists (none named: [])."""
    cards = set()
    for rows in (export.get("numa") or {}).values():
        for row in rows or ():
            if isinstance(row, Mapping) and int(row.get("forward", -1)) >= 0:
                cards.add(int(row["forward"]))
    for row in (export.get("forward") or {}).values():
        cards.update(int(c) for c in row or () if int(c) >= 0)
    return sorted(cards)


def check_slot(
    export: Mapping[str, Any], device_index: int, device_count: int, *, driver=None
) -> int:
    """This engine's NUMA node by its machine's arena export (slot_numa: what its hello names, where the directory
    places its writes), checked against the GPU itself before its pool starts. Raises SlotMismatch -- the engine
    refuses to start the pool, it never runs without the check -- when
      - `device_index` is not one of the `device_count` GPUs this engine sees (torch.cuda.device_count());
      - `device_count` is not the number of GPUs that forward the export's segments (forwarding_cards), when it names
        them;
      - on a context machine (`rank_areas` in its export), `device_count` is not its number of rank areas;
      - the export's node is not the driver's (CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID of `device_index`; `driver`:
        arena.CuMemDriver unless given). A driver that says no NUMA (-1) agrees with a one-node export only.
    Each names the GPU, both nodes or counts, and the likely cause (SLOT_CAUSES)."""
    machine = str(export.get("machine") or "this machine")
    device, count = int(device_index), int(device_count)
    gpu = f"GPU {device} of the {count} this engine sees (torch.cuda.device_count()) on {machine}"
    if not 0 <= device < count:
        raise SlotMismatch(f"{gpu}: no such GPU -- {SLOT_CAUSES}; the pool does not start")
    cards = forwarding_cards(export)
    if cards and len(cards) != count:
        raise SlotMismatch(
            f"{gpu}: {machine}'s arena export is forwarded by {len(cards)} GPUs {cards} -- "
            f"{SLOT_CAUSES}, or a GPU forwards none of its segments; the pool does not start"
        )
    areas = export.get("rank_areas")
    if areas is not None and len(areas) != count:
        raise SlotMismatch(
            f"{gpu}: {machine}'s arena export carves {len(areas)} context rank areas -- "
            f"{SLOT_CAUSES}; the pool does not start"
        )
    numa, rule = _slot_numa(export, device, count)
    try:
        host = int((driver if driver is not None else CuMemDriver()).host_numa(device))
    except Exception as exc:  # noqa: BLE001 - said as the refusal it is
        raise SlotMismatch(
            f"{gpu}: the driver does not say its host NUMA node ({type(exc).__name__}: {exc}); "
            "the pool does not start"
        ) from exc
    nodes = sorted(int(n) for n in export.get("numa") or {})
    if host != numa and not (host < 0 and len(nodes) <= 1):
        raise SlotMismatch(
            f"{gpu}: {machine}'s arena export puts it on NUMA node {numa} ({rule}), its driver on "
            f"node {host} (CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID) -- {SLOT_CAUSES}, or the mover's "
            "devices_by_numa is not this machine's; the pool does not start"
        )
    return numa


def bps_from_env(name: str, default: float, environ: Optional[Mapping[str, str]] = None) -> float:
    """A budget in bytes per second from env `name`, `default` when unset or empty. A value that is not a finite number
    above 0 raises (a typo never lifts a budget)."""
    env = os.environ if environ is None else environ
    raw = str(env.get(name, "") or "").strip()
    if not raw:
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r}: bytes per second, e.g. 48e9") from None
    if not (value > 0.0 and value != float("inf")):
        raise ValueError(f"{name}={raw!r}: bytes per second above 0, e.g. 48e9")
    return value


def source_bps(environ: Optional[Mapping[str, str]] = None) -> Tuple[float, float]:
    """(card, machine) bytes per second: CARD_BPS_ENV and MACHINE_BPS_ENV (`bps_from_env`)."""
    return (
        bps_from_env(CARD_BPS_ENV, CARD_BPS, environ),
        bps_from_env(MACHINE_BPS_ENV, MACHINE_BPS, environ),
    )


# ---------------------------------------------------------------------------------------------------------------
# token buckets


class TokenBucket:
    """A long-run byte rate with a burst allowance (GCRA, as gen_relay.Pacer): `reserve(n, now)` books n bytes and
    returns the seconds to wait before they may go. A rate <= 0 never waits."""

    def __init__(self, rate_bps: float, burst_bytes: float):
        self.rate = float(rate_bps)
        self._ahead_s = float(burst_bytes) / self.rate if self.rate > 0 else 0.0
        self._tat = float("-inf")
        self._lock = threading.Lock()

    def reserve(self, nbytes: int, now: float) -> float:
        if self.rate <= 0 or nbytes <= 0:
            return 0.0
        with self._lock:
            tat = max(self._tat, now)
            wait = max(0.0, tat - self._ahead_s - now)
            self._tat = tat + float(nbytes) / self.rate
        return wait


class SourceLimits:
    """The buckets of the sources this process copies from or to on other machines (see the module doc)."""

    def __init__(
        self,
        local_machine: str,
        *,
        card_bps: float = CARD_BPS,
        machine_bps: float = MACHINE_BPS,
        share: float = 1.0,
        burst_s: float = 0.002,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not 0.0 < float(share) <= 1.0:
            raise ValueError(f"share {share}: this process's part of a source's budget, in (0, 1]")
        self.local_machine = str(local_machine)
        self.card_bps, self.machine_bps = float(card_bps) * share, float(machine_bps) * share
        self._share = float(share)
        self._rates: Dict[
            str, float
        ] = {}  # machines with a budget of their own (`set_machine_bps`)
        self._burst_s = float(burst_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._cards: Dict[Tuple[str, int], TokenBucket] = {}
        self._machines: Dict[str, TokenBucket] = {}
        self.stats = {"limited_bytes": 0, "local_bytes": 0, "waits": 0, "wait_s": 0.0}
        #: per source machine: [bytes booked, waits, seconds waited] -- a measurement (`snapshot`), never a decision
        self._by_machine: Dict[str, List[float]] = {}

    def set_machine_bps(self, machine: str, bps: float) -> None:
        """Copies to / from `machine`'s host memory at most `bps` (times this process's share) instead of the
        default machine budget -- e.g. a context rank's cap on reads from generation machines (ctx_side.ReaderLimits).
        Its bucket is made anew at that rate."""
        rate = float(bps) * self._share
        with self._lock:
            self._rates[str(machine)] = rate
            self._machines[str(machine)] = TokenBucket(rate, rate * self._burst_s)

    def reserve(self, source: Source, nbytes: int) -> float:
        """Book `nbytes` from / to `source`; the seconds to wait before issuing them."""
        if source is None or (
            source[0] == self.local_machine and len(source) < 3
        ):  # local HBM is paced too
            with self._lock:
                self.stats["local_bytes"] += int(nbytes)
            return 0.0
        machine, card = str(source[0]), int(source[1])
        with self._lock:
            c = self._cards.get((machine, card))
            if c is None:
                c = self._cards[(machine, card)] = TokenBucket(
                    self.card_bps, self.card_bps * self._burst_s
                )
            m = self._machines.get(machine)
            if m is None:
                rate = self._rates.get(machine, self.machine_bps)
                m = self._machines[machine] = TokenBucket(rate, rate * self._burst_s)
        now = self._clock()
        wait = max(c.reserve(nbytes, now), m.reserve(nbytes, now))
        with self._lock:
            self.stats["limited_bytes"] += int(nbytes)
            row = self._by_machine.get(machine)
            if row is None:
                row = self._by_machine[machine] = [0, 0, 0.0]
            row[0] += int(nbytes)
            if wait > 0:
                self.stats["waits"] += 1
                self.stats["wait_s"] += wait
                row[1] += 1
                row[2] += wait
        return wait

    def snapshot(self, top: int = 8) -> dict:
        """The limits' measurement for a stats line: the totals, and per source machine (the `top` that waited the
        longest) its bytes, waits and seconds waited, with its own budget when it has one (`set_machine_bps`)."""
        with self._lock:
            rows = sorted(self._by_machine.items(), key=lambda kv: (-kv[1][2], kv[0]))[
                : max(0, int(top))
            ]
            return {
                "limited_bytes": int(self.stats["limited_bytes"]),
                "local_bytes": int(self.stats["local_bytes"]),
                "waits": int(self.stats["waits"]),
                "wait_s": round(self.stats["wait_s"], 3),
                "machines": len(self._by_machine),
                "by_machine": {
                    m: {
                        "bytes": int(r[0]),
                        "waits": int(r[1]),
                        "wait_s": round(r[2], 3),
                        **({"bps": self._rates[m]} if m in self._rates else {}),
                    }
                    for m, r in rows
                },
            }


# ---------------------------------------------------------------------------------------------------------------
# batched copies


def _log(level: str, text: str) -> None:
    try:
        from tensorrt_llm.logger import logger

        getattr(logger, level)(f"[kv-pool remote] {text}")
    except Exception:  # noqa: BLE001 - loaded by path (the mover, the GPU checks): no tensorrt_llm logger there
        print(f"[kv-pool remote] {text}", file=sys.stderr, flush=True)


def _ck_runtime(runtime, ret, what: str):
    """A runtime call's value; raises on its error."""
    err = ret[0] if isinstance(ret, tuple) else ret
    if err != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"{what} failed: {err}")
    return ret[1] if isinstance(ret, tuple) and len(ret) > 1 else None


#: The (runtime, device) each thread's CUDA calls were last bound to by a DeviceGuard: one bind a thread and device
#: (the runtime object itself, not its id: a stand-in's id may come back for another one in the tests).
_THREAD_BOUND = threading.local()
_BINDS_LOGGED: set = set()  # (thread name, device) already logged
_BINDS_LOCK = threading.Lock()


class DeviceGuard:
    """The GPU a pool object's CUDA runtime calls go to, whichever thread makes them (module doc). `bind()` before a
    call: a thread's first one reads its current device (cudaGetDevice) and, if it is not `device`, sets it
    (cudaSetDevice; `on_bind()` counts it, the thread's name is logged once); after that a thread-local read decides,
    no runtime call -- until the thread binds to another device, which binds it back on its next call here. `device`
    None: the creating thread's current device (the engine thread's: the rank's GPU). `make` gives None for a runtime
    stand-in without cudaGetDevice / cudaSetDevice (the CPU tests' minimal ones): nothing is bound there."""

    def __init__(
        self, runtime, device: Optional[int] = None, on_bind: Optional[Callable[[], None]] = None
    ):
        self._rt = runtime
        self.device = int(device) if device is not None else self._current()
        self._on_bind = on_bind

    @classmethod
    def make(
        cls, runtime, device: Optional[int] = None, on_bind: Optional[Callable[[], None]] = None
    ) -> Optional["DeviceGuard"]:
        if not (hasattr(runtime, "cudaGetDevice") and hasattr(runtime, "cudaSetDevice")):
            return None
        return cls(runtime, device, on_bind)

    def _current(self) -> int:
        return int(_ck_runtime(self._rt, self._rt.cudaGetDevice(), "cudaGetDevice"))

    def bind(self) -> None:
        bound = getattr(_THREAD_BOUND, "to", None)
        if bound is not None and bound[0] is self._rt and bound[1] == self.device:
            return
        current = self._current()
        if current != self.device:
            _ck_runtime(
                self._rt, self._rt.cudaSetDevice(self.device), f"cudaSetDevice({self.device})"
            )
            if self._on_bind is not None:
                self._on_bind()
            name = threading.current_thread().name
            with _BINDS_LOCK:
                first = (name, self.device) not in _BINDS_LOGGED
                _BINDS_LOGGED.add((name, self.device))
            if first:
                _log(
                    "info",
                    f"thread {name}: its CUDA calls go to GPU {self.device} (it was on GPU {current})",
                )
        _THREAD_BOUND.to = (self._rt, self.device)


#: CudaEvents.wait without BlockingSync: polls cudaEventQuery, sleeping POLL_FIRST_S, then twice as long each poll up
#: to POLL_MAX_S.
POLL_FIRST_S = 50e-6
POLL_MAX_S = 1e-3
#: Free events CudaEvents keeps for reuse; one released past that is destroyed.
KEEP_EVENTS = 256


class CudaEvents:
    """Events on raw stream handles through the CUDA runtime (staging.mark_stream / wait_mark's calls), recycled.

    Flags, one set an instance (its free list holds only those): cudaEventDisableTiming always, cudaEventBlockingSync
    only with `blocking`, for a host thread that really sleeps in cudaEventSynchronize. Without it (the default) `wait`
    polls cudaEventQuery and sleeps between polls (POLL_FIRST_S doubling to POLL_MAX_S): no core spins, and no event
    starts the driver's per-event BlockingSync handler machinery.

    Never an event per mark (a context engine's save completer spent 99.9 % of its samples in
    cudaEventDestroy of per-batch BlockingSync events -- seconds a call, deep in the kernel driver -- while the
    executor's CUDA calls waited behind it): `record` re-records an event `release` gave back and creates one only when
    none is free; `release` keeps up to `keep` and destroys only past that; `close` destroys the rest. Reuse is safe
    because BatchCopier never touches a mark after `_complete_through` released it: a released batch is complete, so no
    wait, query or guard reads its mark again, and an event is re-recorded only once nothing waits on its last record.

    Every call binds its thread to this instance's GPU first (`guard`, a DeviceGuard: `device`, else the creating
    thread's current device), so a pool thread's first event call never lands on another rank's GPU.

    `flags` names the set; `counts`: created / reused / destroyed events, waits and their polls, and the threads bound
    to the GPU (thread_binds). `runtime`, `sleep`: stand-ins (tests)."""

    def __init__(
        self,
        blocking: bool = False,
        keep: int = KEEP_EVENTS,
        runtime=None,
        sleep: Callable[[float], None] = time.sleep,
        device: Optional[int] = None,
    ):
        if runtime is None:
            try:
                from cuda.bindings import runtime as runtime
            except ImportError:
                from cuda import cudart as runtime
        self._rt = runtime
        self.blocking = bool(blocking)
        self._flags = int(runtime.cudaEventDisableTiming) | (
            int(runtime.cudaEventBlockingSync) if self.blocking else 0
        )
        self.flags = "disable_timing|blocking_sync" if self.blocking else "disable_timing"
        self.keep = max(0, int(keep))
        self._sleep = sleep
        self._lock = threading.Lock()
        self._free: List[Any] = []
        self.counts = dict.fromkeys(
            ("created", "reused", "destroyed", "waits", "polls", "thread_binds"), 0
        )
        self.guard = DeviceGuard.make(runtime, device, on_bind=self._count_bind)

    def _count_bind(self) -> None:
        with self._lock:
            self.counts["thread_binds"] += 1

    def _bind(self) -> None:
        if self.guard is not None:
            self.guard.bind()

    def _ck(self, ret, what: str):
        return _ck_runtime(self._rt, ret, what)

    def record(self, stream: int):
        self._bind()
        with self._lock:
            event = self._free.pop() if self._free else None
            self.counts["created" if event is None else "reused"] += 1
        if event is None:
            event = self._ck(
                self._rt.cudaEventCreateWithFlags(self._flags), "cudaEventCreateWithFlags"
            )
        self._ck(self._rt.cudaEventRecord(event, int(stream)), "cudaEventRecord")
        return event

    def wait(self, event) -> None:
        self._bind()
        with self._lock:
            self.counts["waits"] += 1
        if self.blocking:
            self._ck(self._rt.cudaEventSynchronize(event), "cudaEventSynchronize")
            return
        delay, polls = POLL_FIRST_S, 0
        while not self.query(event):
            polls += 1
            self._sleep(delay)
            delay = min(POLL_MAX_S, delay * 2)
        if polls:
            with self._lock:
                self.counts["polls"] += polls

    def query(self, event) -> bool:
        self._bind()
        ret = self._rt.cudaEventQuery(event)
        err = ret[0] if isinstance(ret, tuple) else ret
        if err == self._rt.cudaError_t.cudaErrorNotReady:
            return False
        self._ck(ret, "cudaEventQuery")
        return True

    def release(self, event) -> None:
        """`event`'s last record ran and nothing reads it any more: kept for the next `record` (destroyed past
        `keep`)."""
        self._bind()
        with self._lock:
            if len(self._free) < self.keep:
                self._free.append(event)
                return
            self.counts["destroyed"] += 1
        self._rt.cudaEventDestroy(event)

    def close(self) -> None:
        """Destroy the free events (an event still out is its holder's to release first)."""
        self._bind()
        with self._lock:
            events, self._free = self._free, []
            self.counts["destroyed"] += len(events)
        for event in events:
            self._rt.cudaEventDestroy(event)

    def stats(self) -> dict:
        with self._lock:
            return {"flags": self.flags, **self.counts, "free": len(self._free)}


@dataclass(eq=False)
class Ticket:
    """What one `BatchCopier.submit` issued. Done once its last batch's event completed (and so every copy of it, the
    stream being in order). `error`: the submit failed part way (it raised after draining the stream; a drain nothing
    could show done leaves the ticket open until a later event or drain shows its copies ran)."""

    id: int
    pages: int
    nbytes: int
    source: Source
    batches: int = 0
    rate_wait_s: float = 0.0
    done: bool = False
    error: str = ""
    sealed: bool = False
    _open: int = 0
    _last: Optional["_Batch"] = None
    _callbacks: List[Callable[["Ticket"], None]] = field(default_factory=list)


@dataclass(eq=False)
class _Batch:
    mark: object  # None: the batch a submit failed in, no event of its own (a later batch or a drain completes it)
    ticket: Ticket
    lo: np.ndarray  # byte ranges the batch reads or writes: [lo, hi)
    hi: np.ndarray
    complete: bool = False


class BatchCopier:
    """Copies on one stream in batches of `batch_pages` pages, an event after each (see the module doc).

    `engine`: has `copy(dsts, srcs, sizes, stream)` (l1_peer CopyEngine, the default: lists of ints; an engine with
    `takes_arrays = True` gets the batch's int64 numpy arrays as they are); `events`: has
    `record(stream) -> event`, `wait(event)`, `query(event) -> bool`, `release(event)` (CudaEvents, the default).
    Waits, queries and releases happen under one lock (no event is released while another thread waits on it);
    submits under another, re-entrant: a `then` callback may run on a submitting thread (the in-flight bound made it
    wait for an older batch) and may itself submit, e.g. a load's read-back. A ticket is `done` once none of its
    copies is queued; a failed one is done too, with `error` set and its `then` callbacks dropped. A submit binds its
    thread to the events' GPU (their DeviceGuard) before the engine's first copy: the copies of a pool thread go to
    the rank's GPU too. `device`: the GPU of the default CudaEvents (else the creating thread's current device)."""

    def __init__(
        self,
        stream: int,
        *,
        engine=None,
        events=None,
        limits: Optional[SourceLimits] = None,
        batch_pages: int = 64,
        max_inflight: int = 4,
        sleep: Callable[[float], None] = time.sleep,
        device: Optional[int] = None,
        yield_after_s: float = 0.0,
        clock: Callable[[], float] = time.perf_counter,
    ):
        if int(batch_pages) < MIN_BATCH_PAGES:
            raise ValueError(
                f"batch_pages {batch_pages}: at least {MIN_BATCH_PAGES} pages per batch"
            )
        if int(max_inflight) < 1:
            raise ValueError(f"max_inflight {max_inflight}: at least 1")
        if engine is None:
            from ..connectors.l1_peer.fabric import CopyEngine

            engine = CopyEngine(batched=True)
        self.stream = int(stream)
        self._engine = engine
        self._events = events if events is not None else CudaEvents(device=device)
        self._guard = getattr(
            self._events, "guard", None
        )  # (a stand-in's events have none: nothing bound)
        self.limits = limits
        self.batch_pages = int(batch_pages)
        self.max_inflight = int(max_inflight)
        self._sleep = sleep
        #: > 0 (ctx_side.LOAD_YIELD_MS_ENV): a submit gives the GIL away (a zero sleep) between two batches once it has
        #: held it that long since its start or its last yield; 0: never.
        self.yield_after_s = float(yield_after_s)
        self._clock = clock
        self._lock = threading.Lock()  # _open and the tickets' fields
        self._event_lock = threading.Lock()  # every events.wait / query / release
        self._submit_lock = threading.RLock()
        self._open: Deque[_Batch] = deque()
        self._ids = 0
        self.stats = {
            "submits": 0,
            "batches": 0,
            "copies": 0,
            "bytes": 0,
            "inflight_waits": 0,
            "guard_waits": 0,
            "rate_wait_s": 0.0,
            "errors": 0,
            "unconfirmed_drains": 0,
            "paths": {},
        }

    # ---- issue ----

    def submit(
        self,
        dsts: Sequence[int],
        srcs: Sequence[int],
        sizes: Sequence[int],
        *,
        page_ends: Optional[Sequence[int]] = None,
        source: Source = None,
        then: Optional[Callable[[Ticket], None]] = None,
    ) -> Ticket:
        """Queue the copies (dst, src, size) on the stream. `page_ends`: the copy index each page ends at (CSR; None:
        one copy per page); batches are cut at page ends every `batch_pages` pages. `source`: the token-bucket key
        of the host memory on another machine the copies read or write. `then(ticket)` runs once every copy ran,
        on whichever thread observes it (`wait`, `done`, `guard`, `drain`, a later submit). Raises after draining
        the stream if issuing fails part way; the ticket then carries `error` (`_drain_after_error`: a drain
        nothing shows done leaves every open batch open)."""
        d = np.asarray(dsts, dtype=np.int64).ravel()
        s = np.asarray(srcs, dtype=np.int64).ravel()
        z = np.asarray(sizes, dtype=np.int64).ravel()
        n = int(z.size)
        if d.size != n or s.size != n:
            raise ValueError(f"{d.size} destinations, {s.size} sources, {n} sizes")
        ends = (
            np.arange(1, n + 1, dtype=np.int64)
            if page_ends is None
            else np.asarray(page_ends, np.int64).ravel()
        )
        if n and (ends.size == 0 or ends[-1] != n or np.any(np.diff(ends) <= 0) or ends[0] <= 0):
            raise ValueError("page_ends must rise strictly to the number of copies")
        if self._guard is not None:
            self._guard.bind()
        with self._lock:
            self._ids += 1
            ticket = Ticket(self._ids, int(ends.size) if n else 0, int(z.sum()), source)
        if then is not None:
            ticket._callbacks.append(then)  # before any batch exists: no completion can miss it
        cuts = [int(c) for c in ends[self.batch_pages - 1 :: self.batch_pages]] if n else []
        if n and (not cuts or cuts[-1] != n):
            cuts.append(n)
        with self._submit_lock:
            start = 0
            held_since = self._clock() if self.yield_after_s > 0 else 0.0
            try:
                for stop in cuts:
                    if (
                        self.yield_after_s > 0
                        and start
                        and self._clock() - held_since >= self.yield_after_s
                    ):
                        self._sleep(
                            0
                        )  # the executor thread gets the interpreter between two batches
                        self.stats["yields"] = self.stats.get("yields", 0) + 1
                        held_since = self._clock()
                    self._issue(ticket, d[start:stop], s[start:stop], z[start:stop])
                    start = stop
            except BaseException as exc:
                ticket.error = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    ticket._callbacks = []  # they mean "every copy ran": not so for this one
                self.stats["errors"] += 1
                self._drain_after_error(ticket, d[start:stop], s[start:stop], z[start:stop])
                raise
            finally:
                self._seal(ticket)
            self.stats["submits"] += 1
        return ticket

    def _issue(self, ticket: Ticket, d: np.ndarray, s: np.ndarray, z: np.ndarray) -> None:
        nbytes = int(z.sum())
        if self.limits is not None:
            wait = self.limits.reserve(ticket.source, nbytes)
            if wait > 0:
                self._sleep(wait)
                ticket.rate_wait_s += wait
                self.stats["rate_wait_s"] += wait
        while True:
            with self._lock:
                oldest = self._open[0] if len(self._open) >= self.max_inflight else None
            if oldest is None:
                break
            self.stats["inflight_waits"] += 1
            self._wait_batch(oldest)
        if getattr(self._engine, "takes_arrays", False):
            path = self._engine.copy(
                d, s, z, self.stream
            )  # no Python object per copy (gen_side.DriverBatchCopy)
        else:
            path = self._engine.copy(d.tolist(), s.tolist(), z.tolist(), self.stream)
        mark = self._events.record(self.stream)
        batch = _Batch(mark, ticket, np.concatenate([s, d]), np.concatenate([s + z, d + z]))
        with self._lock:
            self._open.append(batch)
            ticket.batches += 1
            ticket._open += 1
            ticket._last = batch
        self.stats["batches"] += 1
        self.stats["copies"] += int(z.size)
        self.stats["bytes"] += nbytes
        self.stats["paths"][path] = self.stats["paths"].get(path, 0) + 1

    def _seal(self, ticket: Ticket) -> None:
        with self._lock:
            ticket.sealed = True
            callbacks = self._finish_if_done(ticket)
        self._run(callbacks)

    # ---- completion ----

    def _finish_if_done(self, ticket: Ticket) -> List[Tuple[Callable, Ticket]]:
        """Under self._lock: a sealed ticket with no open batch is done; its callbacks, to run outside the lock."""
        if ticket.done or not ticket.sealed or ticket._open:
            return []
        ticket.done = True
        callbacks, ticket._callbacks = ticket._callbacks, []
        return [(cb, ticket) for cb in callbacks]

    def _complete_through(self, batch: _Batch) -> List[Tuple[Callable, Ticket]]:
        """Under self._event_lock, once `batch`'s event completed: it and every batch before it are complete."""
        callbacks = []
        released = []
        with self._lock:
            if batch.complete:
                return []
            while self._open:
                b = self._open.popleft()
                b.complete = True
                b.ticket._open -= 1
                if b.mark is not None:
                    released.append(b.mark)
                callbacks += self._finish_if_done(b.ticket)
                if b is batch:
                    break
        for mark in released:
            self._events.release(mark)
        return callbacks

    def _wait_batch(self, batch: _Batch) -> None:
        callbacks = []
        with self._event_lock:
            if not batch.complete:
                if batch.mark is not None:
                    self._events.wait(batch.mark)
                else:  # the batch a submit failed in: only a drain of the stream shows it ran
                    why = self._not_drained()
                    if why is not None:
                        raise RuntimeError(
                            f"copy ticket {batch.ticket.id}: the copies its failed submit may have "
                            f"queued cannot be shown run ({why})"
                        )
                callbacks = self._complete_through(batch)
        self._run(callbacks)

    @staticmethod
    def _run(callbacks) -> None:
        for cb, ticket in callbacks:
            cb(ticket)

    def wait(self, ticket: Ticket) -> None:
        """Block until every copy of the ticket ran (raises if its submit failed: those that ran have run)."""
        while True:
            with self._lock:
                if ticket.done:
                    break
                last = ticket._last
            if last is None or (last.complete and not ticket.sealed):
                time.sleep(0.0005)  # another thread is still issuing this ticket
                continue
            self._wait_batch(last)
        if ticket.error:
            raise RuntimeError(f"copy ticket {ticket.id} failed: {ticket.error}")

    def done(self, ticket: Ticket) -> bool:
        """True once every copy of the ticket ran (never blocks)."""
        with self._lock:
            if ticket.done:
                return True
            last = ticket._last
        if last is None:
            return False
        with self._event_lock:
            ran = not last.complete and last.mark is not None and self._events.query(last.mark)
            callbacks = self._complete_through(last) if ran else []
        self._run(callbacks)
        with self._lock:
            return ticket.done

    def guard(self, address: int, nbytes: int) -> int:
        """Before the CPU writes into, reads, or hands on [address, address + nbytes): wait for every queued copy
        that reads or writes any of it. Returns 1 if it had to wait, else 0. Covers copies issued before the call."""
        lo, hi = int(address), int(address) + int(nbytes)
        with self._lock:
            hit = next((b for b in reversed(self._open) if np.any((b.lo < hi) & (b.hi > lo))), None)
        if hit is None:
            return 0
        self.stats["guard_waits"] += 1
        self._wait_batch(hit)
        return 1

    def drain(self) -> None:
        """Wait for every queued copy."""
        with self._lock:
            last = self._open[-1] if self._open else None
        if last is not None:
            self._wait_batch(last)

    def _drain_after_error(
        self, ticket: Ticket, d: np.ndarray, s: np.ndarray, z: np.ndarray
    ) -> None:
        """An issue failed part way: whatever reached the stream must have run before anyone reuses a buffer. The
        batch it failed in (`d`, `s`, `z`: some of its copies may be queued) is open from here on, with no event of
        its own. Once the stream is shown drained (`_not_drained`), every open batch is complete. If nothing shows
        it, none is (I11): all stay open -- their tickets not done, their `then` callbacks not run, `guard` still
        waiting on their bytes -- until a later event or drain shows them run (counted unconfirmed_drains)."""
        failed = _Batch(None, ticket, np.concatenate([s, d]), np.concatenate([s + z, d + z]))
        with self._lock:
            self._open.append(failed)
            ticket._open += 1
            ticket._last = failed
        with self._event_lock:
            why = self._not_drained()
            callbacks = self._complete_through(failed) if why is None else []
        if why is not None:
            self.stats["unconfirmed_drains"] += 1
            if self.stats["unconfirmed_drains"] == 1:
                _log(
                    "error",
                    f"stream {self.stream}: copy ticket {ticket.id} failed part way ({ticket.error}) and "
                    f"nothing shows the stream drained after it ({why}): its copies and those of every open ticket "
                    "stay open until an event shows them run (counted unconfirmed_drains, logged once)",
                )
        self._run(callbacks)

    def _not_drained(self) -> Optional[str]:
        """Under self._event_lock: None once every copy queued on the stream so far is shown run -- an event of the
        copier's own recorded after them and waited for or, if the stream takes none, the engine's `synchronize`
        --, else why not (no `synchronize`, or it failed too)."""
        try:
            mark = self._events.record(self.stream)
            self._events.wait(mark)
            self._events.release(mark)
            return None
        except Exception as exc:  # noqa: BLE001 - the stream itself is broken: synchronize it as a last resort
            why = f"{type(exc).__name__}: {exc}"
        sync = getattr(self._engine, "synchronize", None)
        if sync is None:
            return f"{why}; the engine has no synchronize"
        try:
            sync(self.stream)
        except Exception as exc:  # noqa: BLE001 - nothing shows the stream drained: what is open stays open
            return f"{why}; synchronize: {type(exc).__name__}: {exc}"
        return None

    def pending(self) -> int:
        with self._lock:
            return len(self._open)


class Region(NamedTuple):
    index: int
    address: int
    nbytes: int
    gen: int = 0  # the reservation it was taken under (RegionPool.take; 0: never taken)


class RegionPool:
    """Fixed host regions the data plane reuses (a rank's read-back check area, its landing pad). `take()` hands out a
    free one under a new reservation generation (`Region.gen`); `release(region)` first waits, through every copier
    given, for each queued copy that reads or writes it (I3), then frees it -- only the reservation it was taken
    under may (a stale one is refused: KeyError). `holds(region)` says whether that reservation is still the
    region's: a reader checks it before it uses the bytes. The owner releases a region only once its consumer is
    done too (the mover's verdict); one it never releases stays out for good (a landing pad slice a read may still
    write: retired)."""

    def __init__(self, regions: Sequence[Tuple[int, int]], copiers: Sequence[BatchCopier]):
        self._regions = [Region(i, int(a), int(n)) for i, (a, n) in enumerate(regions)]
        self._copiers = list(copiers)
        self._free: Deque[Region] = deque(self._regions)
        self._out: Dict[int, int] = {}  # index -> the generation it is out under
        self._gen = [0] * len(self._regions)
        self._cv = threading.Condition()

    def take(self, timeout: Optional[float] = None) -> Optional[Region]:
        with self._cv:
            if not self._cv.wait_for(lambda: self._free, timeout):
                return None
            region = self._free.popleft()
            self._gen[region.index] += 1
            self._out[region.index] = self._gen[region.index]
            return region._replace(gen=self._gen[region.index])

    def holds(self, region: Region) -> bool:
        """Whether `region` is out under the reservation it names (taken and not released since)."""
        with self._cv:
            return self._out.get(region.index) == region.gen

    def release(self, region: Region) -> None:
        with self._cv:
            out = self._out.get(region.index)
            if out is None:
                raise KeyError(f"region {region.index} is not out")
            if out != region.gen:
                raise KeyError(
                    f"region {region.index} is out under reservation {out}, not {region.gen} (stale)"
                )
        for copier in self._copiers:
            copier.guard(region.address, region.nbytes)
        with self._cv:
            if (
                self._out.get(region.index) != region.gen
            ):  # (released by another meanwhile: never freed twice)
                raise KeyError(f"region {region.index} was released meanwhile")
            del self._out[region.index]
            self._free.append(self._regions[region.index])
            self._cv.notify()

    def in_use(self) -> int:
        with self._cv:
            return len(self._out)


# ---------------------------------------------------------------------------------------------------------------
# page copies


def page_copies(
    regions: Sequence[Tuple[int, int]], runs: Sequence[Tuple[int, int]], *, to_host: bool
):
    """(dsts, srcs, sizes) moving one page between its device regions ((address, bytes) in region order) and its
    host bytes, the concatenation of its grain runs ((address, bytes), at least the page's bytes). A region that
    straddles two runs takes one copy per run. `to_host`: device -> host (save, pre-copy, read-back)."""
    host = clip_pieces(runs, sum(int(n) for _, n in regions))
    return pair_pieces(host, regions) if to_host else pair_pieces(regions, host)


def plan_copies(
    pages: Sequence[Tuple[Sequence[Tuple[int, int]], Sequence[Tuple[int, int]]]], *, to_host: bool
):
    """`page_copies` of every (regions, runs) page: (dsts, srcs, sizes, page_ends) for `BatchCopier.submit`."""
    dsts: List[int] = []
    srcs: List[int] = []
    sizes: List[int] = []
    ends: List[int] = []
    for regions, runs in pages:
        d, s, z = page_copies(regions, runs, to_host=to_host)
        dsts += d
        srcs += s
        sizes += z
        ends.append(len(sizes))
    return dsts, srcs, sizes, ends


#: A layer group's page regions as arrays (ctx_side.LOAD_PLAN_NUMPY_ENV): page p's region r is at bases[r] + strides[r]
#: x p and holds sizes[r] bytes -- a V2 layout's (connectors/mooncake_store/addressing.py: base + stride x page).
RegionTable = Tuple[np.ndarray, np.ndarray, np.ndarray]


def region_table(
    device_regions: Callable[[int, int], Sequence[Tuple[int, int]]],
    group: int,
    probe_pages: Sequence[int] = (0, 1, 2),
) -> Optional[RegionTable]:
    """The group's RegionTable derived from `device_regions(group, page)` at `probe_pages` (the first two give the
    bases and strides, every other one must agree, region by region); None if they do not -- the regions are not
    affine in the page index, and the per-page path must plan them."""
    rows = [[(int(a), int(n)) for a, n in device_regions(group, int(p))] for p in probe_pages]
    if len(rows) < 2 or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        return None
    p0, p1 = int(probe_pages[0]), int(probe_pages[1])
    a0 = np.array([a for a, _ in rows[0]], dtype=np.int64)
    a1 = np.array([a for a, _ in rows[1]], dtype=np.int64)
    sizes = np.array([n for _, n in rows[0]], dtype=np.int64)
    if (a1 - a0).size and np.any((a1 - a0) % (p1 - p0)):
        return None
    strides = (a1 - a0) // (p1 - p0)
    bases = a0 - strides * p0
    for p, r in zip(probe_pages, rows):
        if not (
            np.array_equal(np.array([a for a, _ in r], dtype=np.int64), bases + strides * int(p))
            and np.array_equal(np.array([n for _, n in r], dtype=np.int64), sizes)
        ):
            return None
    return bases, strides, sizes


def plan_rows_table(
    tables: Dict[int, RegionTable],
    rows: Sequence[Tuple[int, int, Sequence[Tuple[int, int]]]],
    *,
    to_host: bool,
):
    """`plan_copies` of (group, page index, host pieces) rows, the device regions from `tables` (RegionTable by
    group): runs of consecutive rows of one group whose host bytes are one piece of at least the page's bytes are
    planned as arrays -- one copy per region, page-major in region order, exactly plan_copies' copies for them --,
    any other row through page_copies. (dsts, srcs, sizes, page_ends) int64 arrays for `BatchCopier.submit`."""
    parts_d: List[np.ndarray] = []
    parts_s: List[np.ndarray] = []
    parts_z: List[np.ndarray] = []
    counts: List[np.ndarray] = []
    i, n = 0, len(rows)
    while i < n:
        group, _page, host = rows[i]
        bases, strides, sizes = tables[group]
        need = int(sizes.sum())
        if len(host) == 1 and int(host[0][1]) >= need:
            j = i + 1
            while (
                j < n
                and rows[j][0] == group
                and len(rows[j][2]) == 1
                and int(rows[j][2][0][1]) >= need
            ):
                j += 1
            pages = np.fromiter((int(r[1]) for r in rows[i:j]), dtype=np.int64, count=j - i)
            starts = np.fromiter((int(r[2][0][0]) for r in rows[i:j]), dtype=np.int64, count=j - i)
            offsets = np.cumsum(sizes) - sizes
            dev = (bases[None, :] + strides[None, :] * pages[:, None]).ravel()
            hst = (starts[:, None] + offsets[None, :]).ravel()
            z = np.broadcast_to(sizes, (j - i, sizes.size)).ravel()
            parts_d.append(hst if to_host else dev)
            parts_s.append(dev if to_host else hst)
            parts_z.append(z)
            counts.append(np.full(j - i, sizes.size, dtype=np.int64))
            i = j
            continue
        regions = list(zip((bases + strides * int(_page)).tolist(), sizes.tolist()))
        d, s, z = page_copies(regions, host, to_host=to_host)
        parts_d.append(np.asarray(d, dtype=np.int64))
        parts_s.append(np.asarray(s, dtype=np.int64))
        parts_z.append(np.asarray(z, dtype=np.int64))
        counts.append(np.array([len(z)], dtype=np.int64))
        i += 1
    if not counts:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty, empty
    return (
        np.concatenate(parts_d),
        np.concatenate(parts_s),
        np.concatenate(parts_z),
        np.cumsum(np.concatenate(counts)),
    )


def host_memory_now() -> dict:
    """This machine's memory and this process's now, bytes: MemFree and MemAvailable (/proc/meminfo), every NUMA node
    with memory its MemFree (/sys/devices/system/node), and VmRSS / VmPTE / VmPin (/proc/self/status). A field that
    cannot be read is left out."""

    def kib(path: str, keys: Sequence[str], node: bool = False) -> Dict[str, int]:
        out: Dict[str, int] = {}
        try:
            with open(path) as f:
                for line in f:
                    parts = line.split()
                    if node:  # "Node 0 MemFree:   123 kB"
                        parts = parts[2:]
                    if len(parts) >= 2 and parts[0].rstrip(":") in keys and parts[1].isdigit():
                        out[parts[0].rstrip(":")] = int(parts[1]) * 1024
        except OSError:
            pass
        return out

    out: Dict[str, Any] = dict(kib("/proc/meminfo", ("MemFree", "MemAvailable")))
    nodes: Dict[int, int] = {}
    root = "/sys/devices/system/node"
    try:
        names = sorted(n for n in os.listdir(root) if n.startswith("node") and n[4:].isdigit())
    except OSError:
        names = []
    for name in names:
        info = kib(os.path.join(root, name, "meminfo"), ("MemTotal", "MemFree"), node=True)
        if info.get("MemTotal") and "MemFree" in info:
            nodes[int(name[4:])] = info["MemFree"]
    out["numa_free"] = nodes
    out.update(kib("/proc/self/status", ("VmRSS", "VmPTE", "VmPin")))
    return out


def host_memory_delta(before: Mapping, after: Mapping) -> dict:
    """Two host_memory_now readings, GiB, and what changed between them (after - before): the imports' cost here."""
    gib = lambda b: None if b is None else round(int(b) / (1 << 30), 3)  # noqa: E731

    def num(d, k):
        return d.get(k)

    out = {"before": {}, "after": {}, "change": {}}
    for k in ("MemFree", "MemAvailable", "VmRSS", "VmPTE", "VmPin"):
        b, a = num(before, k), num(after, k)
        out["before"][k], out["after"][k] = gib(b), gib(a)
        out["change"][k] = None if a is None or b is None else gib(int(a) - int(b))
    nb, na = before.get("numa_free") or {}, after.get("numa_free") or {}
    for n in sorted(set(nb) | set(na), key=int):
        b, a = nb.get(n), na.get(n)
        out["before"][f"numa{n}_free"], out["after"][f"numa{n}_free"] = gib(b), gib(a)
        out["change"][f"numa{n}_free"] = None if a is None or b is None else gib(int(a) - int(b))
    return out
