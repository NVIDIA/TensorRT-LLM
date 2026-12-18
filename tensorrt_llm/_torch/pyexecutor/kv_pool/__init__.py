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
"""The unified KV pool.

One owner per object at any time (a full-attention extent of up to 32 blocks, a window snapshot, a rewind tail): the
generation rank's pages while it decodes, a host arena slot once its copy landed and matched the writer's signature,
the context rank's pages only while it prefills. A directory process keeps owners, read counts, versions and ages;
movers on every machine sign, check landings and read back loads; the engines copy with the copy engine straight from
and to arena addresses (this machine over C2C, other machines over NVLink).

Modules (each owns its part; the interfaces between them are `protocol` and `arena.HostArena`):
- `protocol`: the messages and identifiers every process speaks (spec 2.3).
- `layout`: the layout fingerprint and which layer group is full attention / a window.
- `arena`: host arena backends behind one interface (own cuMem arena by default, anonymous memory, Mooncake as an
  allocator); mapping only -- the free lists live in the directory.
- `directory`, `client`, `remote`, `mover`, `ctx_side`, `gen_side`: see their module docs.

Every switch is off by default; `settings()` reads them once per process.
"""

import dataclasses
import os
import sys
import threading
from typing import Dict

#: off | copy | unique. `copy`: the pool replaces the store but keeps write-through (the context rank writes new
#: full-attention blocks into the arena, no move at hand-off, no pre-copy) -- an attribution arm only. `unique`: the
#: generation rank's pages are the only copy while it decodes.
POOL_ENV = "TRTLLM_KV_POOL"
DIRECTORY_ENV = "TRTLLM_KV_POOL_DIRECTORY"  # the directory's address file
#: The directory's starting pre-copy budget per generation GPU (GiB/s; it adapts on the measured step tax, the same on
#: every rank of an instance).
PRECOPY_GIBPS_ENV = "TRTLLM_KV_POOL_PRECOPY_GIBPS"
PRECOPY_LEAD_S_ENV = "TRTLLM_KV_POOL_PRECOPY_LEAD_S"
READBACK_ENV = "TRTLLM_KV_POOL_READBACK"  # share of every load read back and checked (1.0)
REFERENCE_ENV = "TRTLLM_KV_POOL_REFERENCE"  # gates only: also write through the mainline store, compare every load
ARENA_ENV = "TRTLLM_KV_POOL_ARENA"  # cumem | anon | mooncake: the host arena backend (arena.py)
#: M4 load-is-move, off unless 1 (the same switch on the directory and every context rank): a continuing request's
#: private segments leave the host once its pages are the verified one copy and its first pass ran, not at its
#: hand-off (directory.py's module doc; ctx_side.CtxPool `moved`).
LOAD_IS_MOVE_ENV = "TRTLLM_KV_POOL_LOAD_IS_MOVE"
#: A context rank's per-request timeline, off unless 1: one JSON line a request when its pool life ends (hand-off or
#: release), written by the pool's directory thread; the executor thread only notes times (ctx_side.Timeline).
TIMELINE_ENV = "TRTLLM_KV_POOL_REQ_TIMELINE"
#: The rewind (mainline's TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL): on unless 0. A context rank's lookups carry its
#: connector's rewind tail, so a request resumes at the point where its chain leaves the tables when an end at most
#: that far deeper holds that point's window in its snapshot (directory._on_lookup `tail`), as mainline's lookup does;
#: 0 is the ablation -- exact ends only.
REWIND_TAIL_ENV = "TRTLLM_KV_POOL_REWIND_TAIL"
#: Landed after the H2D (the coordinator's (c)), off unless 1: a load is reported landed -- its request may compute
#: -- once its host-to-device copies ran; its read-back goes on behind them on the loader's stream. Five guards hold
#: until the verdict: the hand-off waits for it (the send gate), the request's saves are published only after it
#: (CtxPool.snapshot), the reuse tree commits nothing of it before it (the executor's commit hold), load-is-move frees
#: host copies only after it, and a bad one restarts the request (take_bad_verdicts, SendGate's restart) -- its
#: grants given up, counted; a page the read-back reads is reused only once it ran (the worker's after_readback).
LANDED_AFTER_H2D_ENV = "TRTLLM_KV_POOL_LANDED_AFTER_H2D"
#: The readable ctx copy (off unless 1; the same switch on the directory and every context rank): after a
#: hand-off the context rank's FA pages of the chain stay readable over its NIC until the chain landed on the host --
#: its source (`ctx_source`: the KV pool and the FA generation words registered with a NIXL agent, the victim
#: lender's when it lends), the hand-off's `copy` (each block's page and generation word), the pages raised to
#: priority 90 in the reuse tree and lowered to its 35 at `copy_done` or after CTX_COPY_S (ctx_side.CtxPool).
CTX_COPY_ENV = "TRTLLM_KV_POOL_CTX_COPY"
#: The landing pad's pieces in flight per load, off (two) unless set: a context rank's loaders keep that many pulls of
#: a generation rank's or a lender's HBM out at once (ctx_side.pad_inflight; the depth alone -- measured: eight is the
#: knee). Checks are unchanged: a piece is copied H2D only once its check passed.
PAD_INFLIGHT_ENV = "TRTLLM_KV_POOL_PAD_INFLIGHT"
#: Load liveness (the coordinator's generic fixes, the context rank's part), off unless 1 (set it alike on every ctx
#: rank): a prefix load through the landing pad -- a generation rank's or a lender's HBM -- never loops. A load that
#: fails re-offerable recomputes instead (counted load_deadline_recompute, its blocks and tokens) once the request's
#: first load is LOAD_DEADLINE_S_ENV old or one source left UNANSWERED_MAX_ENV of its pulls unanswered in a row; every
#: source a load could not read rides its grants' load_done (`unreadable`: kind, source, why, the blocks -- the
#: directory quarantines the source). A pad slice whose pull was answered unsafe, or not answered at all, is retired
#: for good (slices_retired, by source): NIXL's release and remove_remote_agent do not stop a posted read, so neither
#: a `pull_ended` nor a timeout makes it safe -- only a late answer that the read did not write (read, failed, void,
#: refused) brings it back. Below PAD_FLOOR_SLICES_ENV usable slices the rank's pad loads recompute (counted
#: pad_floor_recompute) instead of starving on the slices left. (PAD_FENCE_ENV: the mover's synchronous fence of a
#: source, which alone could free retired slices -- reserved, off.)
LOAD_LIVENESS_ENV = "TRTLLM_KV_POOL_LOAD_LIVENESS"
#: The pull descriptors merged, off unless 1 (the mover's environment; mover.NixlPullSource `merge`): a read's
#: neighbouring descriptors -- following each other on both sides, inside one VMM chunk and one of the agent's own
#: registrations -- go as one. On Muse Spark's V2 layout (a pool a region) nothing has neighbours on both sides: it
#: joins nothing and costs its Python (v2 depth 8: 0.126 -> 0.134 s/GiB); apart from PAD_INFLIGHT_ENV since.
PAD_MERGE_ENV = "TRTLLM_KV_POOL_PAD_MERGE"
#: The pull descriptors built by numpy and handed to NIXL as arrays, off unless 1 (the mover's environment;
#: mover.NixlPullSource `fast_descs`): the same descriptors, in the same order, as the per-piece Python loop -- which,
#: with NIXL's own conversion of a list of tuples, was the mover's CPU ceiling on the V2 layout (v2 depth 8:
#: 995.6 descriptors a 32 MiB piece, descs 1.98 s + the agent's lock 3.28 s in a 5.2 s run, 8.4 GB/s). A read the fast
#: path cannot take as it is (a page in several spans, a piece over a VMM chunk, an address no registration holds)
#: goes the Python way.
PAD_FAST_DESCS_ENV = "TRTLLM_KV_POOL_PAD_FAST_DESCS"
#: The mover's native core, off unless 1 (the mover's environment; mover.Mover `native`): its tasks' pages as arrays
#: end to end, hashed and scanned on worker threads of _kvpool_native's own -- pinned per NUMA node, never holding the
#: Python lock --, each task's verdict summed there and answered by one completion thread, and a pull's NIXL
#: descriptors built there as arrays (binary search over the registrations). The same signatures, verdicts and
#: answers as the Python path; a mover told 1 that cannot load the extension, or whose pass disagrees with
#: python-xxhash, refuses to serve (rc 2), never falls back silently.
MOVER_NATIVE_ENV = "TRTLLM_KV_POOL_MOVER_NATIVE"

MODES = ("off", "copy", "unique")
ARENAS = ("cumem", "anon", "mooncake")


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else float(default)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not a number") from exc


@dataclasses.dataclass(frozen=True)
class PoolSettings:
    mode: str = "off"
    directory: str = ""
    precopy_gibps: float = 2.5
    precopy_lead_s: float = 1.5
    readback: float = 1.0
    reference: bool = False
    arena: str = "cumem"
    load_is_move: bool = False
    timeline: bool = False

    @property
    def on(self) -> bool:
        return self.mode != "off"

    @property
    def unique(self) -> bool:
        return self.mode == "unique"

    def check(self) -> "PoolSettings":
        if self.mode not in MODES:
            raise ValueError(f"{POOL_ENV}={self.mode!r}: one of {MODES}")
        if self.arena not in ARENAS:
            raise ValueError(f"{ARENA_ENV}={self.arena!r}: one of {ARENAS}")
        if self.on and not self.directory:
            raise ValueError(f"{POOL_ENV}={self.mode} needs {DIRECTORY_ENV}")
        if not 0.0 <= self.readback <= 1.0:
            raise ValueError(f"{READBACK_ENV}={self.readback}: a share in [0, 1]")
        if self.precopy_gibps <= 0 or self.precopy_lead_s < 0:
            raise ValueError(f"{PRECOPY_GIBPS_ENV} must be > 0 and {PRECOPY_LEAD_S_ENV} >= 0")
        return self


def settings() -> PoolSettings:
    """The process's pool switches (environment, read on every call: callers keep the result)."""
    return PoolSettings(
        mode=os.environ.get(POOL_ENV, "off").strip() or "off",
        directory=os.environ.get(DIRECTORY_ENV, "").strip(),
        precopy_gibps=_float(PRECOPY_GIBPS_ENV, 2.5),
        precopy_lead_s=_float(PRECOPY_LEAD_S_ENV, 1.5),
        readback=_float(READBACK_ENV, 1.0),
        reference=os.environ.get(REFERENCE_ENV, "0").strip() == "1",
        arena=os.environ.get(ARENA_ENV, "cumem").strip() or "cumem",
        load_is_move=os.environ.get(LOAD_IS_MOVE_ENV, "0").strip() == "1",
        timeline=os.environ.get(TIMELINE_ENV, "0").strip() == "1",
    ).check()


#: What this process did with Mooncake, counted where it happens: Mooncake store clients it made
#: (connectors/mooncake_store/worker._open_store) and master addresses it read from a file or the environment
#: (connectors/mooncake_store/config._resolve_indirect_address). Pool-only (`pool_only`): both stay 0, which
#: `check_pool_only` asserts when a rank's pool starts.
MOONCAKE_USE = {"store_clients": 0, "master_address_reads": 0}

#: Device-to-host bytes this process queued on the copy engine for the KV connector, by purpose -- measurement only,
#: every arm (the executor's iteration line: profiling._d2h_fields): "save", a pass's pages copied into host memory
#: (the pool's copy-on-save into its arena, ctx_side.CtxPool._snapshot_now, and the Mooncake connector's copy-on-save
#: into its ring, connectors/mooncake_store/worker._queue_snapshot); "readback", the pool's read-back of loaded pages
#: into its check area (ctx_side.CtxPool._queue_read_back); "precopy", a generation rank's pre-copies into its arena
#: (gen_side.D2HPush). Counted when the copies are queued, one add a batch (never a page).
D2H_KINDS = ("save", "readback", "precopy")
_D2H = dict.fromkeys(D2H_KINDS, 0)
_D2H_LOCK = threading.Lock()


def note_d2h(kind: str, nbytes: int) -> None:
    """`nbytes` of device-to-host copies queued for `kind` (one of D2H_KINDS)."""
    with _D2H_LOCK:
        _D2H[kind] += int(nbytes)


def d2h_bytes() -> Dict[str, int]:
    """The device-to-host bytes queued so far, by D2H_KINDS."""
    with _D2H_LOCK:
        return dict(_D2H)


def prefer_pinned() -> bool:
    """tensorrt_llm._utils.prefer_pinned() once tensorrt_llm is loaded, else True (this package loads without it)."""
    utils = sys.modules.get("tensorrt_llm._utils")
    return True if utils is None else bool(utils.prefer_pinned())


def pool_only() -> bool:
    """The pool on (copy or unique) without the gates' reference arm: no Mooncake master runs, and nothing in this
    process opens a Mooncake store client or reads a master address."""
    mode = os.environ.get(POOL_ENV, "off").strip() or "off"
    return mode != "off" and os.environ.get(REFERENCE_ENV, "0").strip() != "1"


def check_pool_only(side: str, rank: int):
    """At a rank's pool start: in pool-only mode the line the smoke readout keys on (without the `[kv-pool <side>]`
    prefix its side's log adds), or RuntimeError if this process made a Mooncake store client or read a master
    address -- a design leak, never run past. None when not pool-only."""
    if not pool_only():
        return None
    clients, reads = MOONCAKE_USE["store_clients"], MOONCAKE_USE["master_address_reads"]
    if clients or reads:
        raise RuntimeError(
            f"[kv-pool {side}] rank {rank}: pool-only ({POOL_ENV}="
            f"{os.environ.get(POOL_ENV, '').strip()}, no reference arm), but this process made "
            f"{clients} Mooncake store client(s) and read a master address {reads} time(s)"
        )
    return f"rank {rank}: pool-only: no Mooncake client, master address unread"
