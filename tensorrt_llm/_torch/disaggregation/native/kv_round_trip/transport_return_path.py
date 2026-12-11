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
"""Return path: the generation (GEN) side's copy engine writes the parked prompt pages straight into the
context (CTX) destination pages, through fabric imports of the CTX cache pools; nothing runs on the CTX GPU.

Data movement, credits, completion and fences run on native engine threads (``return_path_native``): the GEN engine
sends READY, receives the plan and its one credit, submits copy-engine batches of ``ReturnPathConfig.ce_batch``
descriptors, waits for their event and reports the credit; the CTX engine plans each flow (runs contiguous on both
sides), grants it one credit for every run, and reports each destination when every writer finished. Python does
three things per return: on the GEN executor it enqueues the READY (``gen_submit``); on the CTX one
``kv-round-trip-return-ctx`` thread looks the request up in the core, takes the destination and hands the core's
``ReturnMeta`` fragments to the engine's planner; on the GEN one ``kv-round-trip-return-gen`` thread hands completed
answers to the core in batches.

Engine failures: an engine that stops (``alive()`` False: a copy in doubt, or its thread threw) is logged at ERROR
once and counted ``engine_failed``; the GEN side then drops every later return at once, and the CTX side gives a
destination it can no longer plan back to the core (detail ``engine``).

Lifetime rules: the GEN engine answers a flow only after every copy it issued for that flow completed, and after a
CTX cancel or a core abort it first fences the CTX (``KV_ROUND_TRIP_RETURN_PATH_ABORT``); the core's abort suppresses
the answer. The CTX engine retires a credit only after the GEN reported it (or fenced the flow); a credit whose writer
never reports, or reports it in doubt (a copy whose end the GEN engine cannot prove; that engine then stops), is retired
by the orphan timer (``reuse_after_s`` after the credit), and its destination reported FAILED with detail
``unfenced``; the core reuses it at once then. The timer is safe whatever the GEN executor does, because the GEN
engine bounds every store itself: it issues no copy of a flow later than ``write_window_s`` after its READY left,
and a watchdog thread kills the GEN process when a copy is still outstanding ``copy_bound_s`` after its
issue. ``reuse_after_s`` (W + C + a margin) is later than any store of a credit the CTX planned after it
received the READY. On the GEN, a flow is in flight (``gen_inflight``) until it is answered or, after an abort,
until every copy it issued completed; the GEN core closes a dropped or aborted return whose CTX stays silent once
nothing of it is in flight.

Liveness and epochs: each GEN peer pings its CTX rank every ``heartbeat_s``; a side that hears nothing for
``peer_dead_s``, or hears another epoch, declares the other dead. A CTX that drops a GEN session tells its core
(``ctx_peer_gone``), which ends that GEN rank's records as misses; a destination such a record handed out is
still reused only under the core's reuse bound. A GEN that declares a CTX peer dead answers its returns to that
peer DROPPED (a return with copies pending once they completed), forgets the peer (``has_peer`` is False, so the
next receive that names the rank fetches its info again) and unmaps the peer's imports once the engine released
it. Every READY names the CTX epoch the GEN imported, and a CTX answers a READY for another epoch DROPPED
(``stale_epoch_ready``), so a CTX restarted at the same endpoint never receives a copy translated through the
imports of the process before it. Connecting a CTX rank again with a new epoch retires the old peer the same way.

Graceful exit: the context core announces its exit after its exit fences (``ctx_gone``:
``KV_ROUND_TRIP_RETURN_PATH_CTX_GONE``, the GEN drops the peer at once), and the CTX engine cancels its live flows and
waits ``write_window_s`` + 1 s for them. The GEN engine's exit waits ``stop_wait_s`` for its pending copies and its copy
stream, says
``KV_ROUND_TRIP_RETURN_PATH_GEN_GONE`` (the CTX drops the session at once), and closes its sockets with a 1 s linger;
the imports are unmapped only when it drained (``gen_exit_drained``; else ``exit_imports_kept``).

Settings (``ReturnPathConfig``: constants, not read from the environment):

====================  ==========  ===================================================================
``ce_batch``          256         copy descriptors per ``cuMemcpyBatchAsync`` call
``stream_priority``   1           > 0: the GEN copies run at the lowest stream priority
``write_window_s``    4           GEN: no copy of a flow later than this after its READY (W)
``copy_bound_s``      30          GEN: a copy outstanding this long after its issue kills the process (C)
``reuse_after_s``     120         CTX: a credit without a writer report for this long is retired unfenced
``poll_us``           100         engine poll period while copies are pending
``stats_s``           30          period of the ``[kv-round-trip-return]`` summary log line
``info_attempt_s``    5           GEN: resend period of a CTX info request
``info_deadline_s``   300         GEN: give up a CTX info fetch after this long
``heartbeat_s``       1           GEN: ping period of each CTX peer
``peer_dead_s``       10          either side: a peer silent this long is dead
``stop_wait_s``       10          GEN exit: the pending copies and the copy stream are waited for this long
====================  ==========  ===================================================================

The CTX engine binds the address of this host's name (``gethostbyname(gethostname())``).

The CTX role needs this rank's cache pool ranges (``Sender.round_trip_pool_ranges``), which it exports through the same
fabric export the forward direct store uses; without them the role is not available.

With ``TRTLLM_KV_ROUND_TRIP_VERIFY`` on (``KvRoundTripConfig.verify``) the plans are also checked for overlapping
destinations, and the returns' content is checked (``return_path_verify``): the GEN appends hashes of
``KvRoundTripConfig.verify_blocks`` sampled blocks (every block with ``all``) to the READY, and the CTX hashes the
landed bytes before it reports the return; a mismatch reports the return FAILED (``verify_content``, counted
``verify_content_mismatch``), so its destination goes back and the chain is not landed, and so does a CTX hash that
cannot be computed (``verify_content_error``). The GEN side needs its own pool layout (``set_content_layout``); without
it no hash is sent. Limits and cost: ``return_path_verify``.
"""

import collections
import dataclasses
import itertools
import os
import socket
import struct
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from .records import Answer, AwayView, CtxStatus, Lookup, ReturnRequest, pack_ready, unpack_ready
from .return_path_native import (
    PEER_DEAD,
    NativeCtx,
    NativeGen,
    ReturnPathEngineError,
    last_error,
    load,
)
from .return_path_verify import FlowCheck, ctx_flow_check, ctx_mismatches, device_has_room, gen_tail
from .transport import PeerSetup, ReturnTransport, register_transport

MSG_INFO_REQUEST = b"KV_ROUND_TRIP_RETURN_PATH_INFO_REQUEST"
MSG_INFO = b"KV_ROUND_TRIP_RETURN_PATH_INFO"
_INFO_VERSION = 1
# version, epoch, ctx rank, two unused fields (always 0), flags, handles bytes
_INFO_HEAD = struct.Struct("<BQiQQBI")
_FLAG_DIRECT = 1  # the CTX pools are exported: always set by this version
_FLAG_IDENTITY = 2  # same address space (tests, one process): no import needed
# READY tail: the flow id and the epoch of the CTX process whose pools the GEN imported.
_FLOW_TAIL = struct.Struct("<QQ")


@dataclasses.dataclass
class ReturnPathConfig:
    """Return path engine and transport settings: constants at the tuned values (module docstring).
    Tests change fields of their own instance; nothing reads them from the environment."""

    ce_batch: int = 256
    stream_priority: int = 1
    # The lifetime bounds (``KvRoundTripConfig`` ``gen_deadline_ms``, ``copy_bound_s``, ``reuse_after_s``; the process
    # transport takes them from there).
    write_window_s: float = 4.0
    copy_bound_s: float = 30.0
    reuse_after_s: float = 120.0
    poll_us: int = 100
    # The address the CTX engine binds; empty = this host's name (``_default_host``). Tests bind loopback.
    bind_host: str = ""
    # The port the CTX engine binds; 0 = any free port. Tests restart a CTX rank at the same endpoint with it.
    bind_port: int = 0
    stats_s: float = 30.0
    info_attempt_s: float = 5.0
    info_deadline_s: float = 300.0
    heartbeat_s: float = 1.0
    peer_dead_s: float = 10.0
    # GEN exit: the copies still pending, then the copy stream, are waited for this long; the imported pools are
    # unmapped only when the engine drained. The CTX exit waits W + 1 s for its live flows.
    stop_wait_s: float = 10.0

    def __post_init__(self) -> None:
        if self.ce_batch <= 0 or self.stop_wait_s <= 0:
            raise ValueError(f"invalid return path settings: {self}")
        if self.info_attempt_s <= 0 or self.info_deadline_s < self.info_attempt_s:
            raise ValueError(f"invalid return path info fetch settings: {self}")
        if self.heartbeat_s <= 0 or self.peer_dead_s <= self.heartbeat_s:
            raise ValueError(f"invalid return path liveness settings: {self}")
        if (
            self.write_window_s <= 0
            or self.copy_bound_s <= 0
            or self.reuse_after_s <= self.write_window_s + self.copy_bound_s
        ):
            raise ValueError(f"invalid return path lifetime bounds (reuse after > W + C): {self}")

    @classmethod
    def from_kv_round_trip(cls, config: Any) -> "ReturnPathConfig":
        """The default settings, with the lifetime bounds of ``config`` (a ``KvRoundTripConfig``; None: the
        defaults)."""
        if config is None or not hasattr(config, "reuse_after_s"):
            return cls()
        return cls(
            write_window_s=int(config.gen_deadline_ms) / 1e3,
            copy_bound_s=float(config.copy_bound_s),
            reuse_after_s=float(config.reuse_after_s),
        )


def _default_host() -> str:
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


def _log(msg: str) -> None:
    try:
        from tensorrt_llm import logger

        logger.info(msg)
    except (ImportError, OSError):
        print(msg)


def _log_error(msg: str) -> None:
    try:
        from tensorrt_llm import logger

        logger.error(msg)
    except (ImportError, OSError):
        print(msg)


def pack_info(
    epoch: int,
    ctx_rank: int,
    endpoint: str,
    region_base: int,
    region_size: int,
    flags: int,
    handles: bytes,
) -> bytes:
    ep = endpoint.encode()
    return (
        _INFO_HEAD.pack(
            _INFO_VERSION, epoch, ctx_rank, region_base, region_size, flags, len(handles)
        )
        + handles
        + struct.pack("<H", len(ep))
        + ep
    )


def unpack_info(data: bytes) -> Dict[str, Any]:
    ver, epoch, ctx_rank, base, size, flags, nh = _INFO_HEAD.unpack_from(data, 0)
    if ver != _INFO_VERSION:
        raise ValueError(f"return path info version {ver}, expected {_INFO_VERSION}")
    pos = _INFO_HEAD.size
    handles = data[pos : pos + nh]
    pos += nh
    (ne,) = struct.unpack_from("<H", data, pos)
    endpoint = data[pos + 2 : pos + 2 + ne].decode()
    return dict(
        epoch=epoch,
        ctx_rank=ctx_rank,
        region_base=base,
        region_size=size,
        flags=flags,
        handles=handles,
        endpoint=endpoint,
    )


@dataclasses.dataclass
class _GenPeer:
    peer_id: int
    ctx_instance: str
    ctx_rank: int
    epoch: int
    direct_ok: bool
    imported: Any = None  # PeerPools, closed at shutdown


@dataclasses.dataclass
class _ParkedFlow:
    ident: bytes
    flow: int
    gen_rank: int
    view: AwayView
    t: float
    content_tail: bytes = b""  # the READY's content hashes (VERIFY only)


class ReturnPathTransport(ReturnTransport):
    """Return path for one rank. ``role`` is ``"ctx"`` or ``"gen"``.

    CTX arguments: ``pool_ranges`` (``(base, size)`` of the CTX FA pools the GEN writes; required),
    ``export_fn(ranges) -> bytes`` (fabric handle export; None = ``bounce.direct_store.export_pool_handles``;
    ``identity=True`` skips export for a single-process test).

    GEN arguments: ``source_ranges`` (``(base, size)`` of the GEN FA pools; copies are only issued from them),
    ``import_fn(handles, device_id)`` (None = ``bounce.direct_store.PeerPools``).
    """

    name = "return_path"
    remote_writer = True

    def __init__(
        self,
        role: str,
        *,
        instance_name: str,
        instance_rank: int,
        device_id: int,
        config: Optional[ReturnPathConfig] = None,
        cuda: bool = True,
        pool_ranges: Sequence[Tuple[int, int]] = (),
        source_ranges: Sequence[Tuple[int, int]] = (),
        export_fn: Optional[Callable[[Sequence[Tuple[int, int]]], bytes]] = None,
        import_fn: Optional[Callable[[bytes, int], Any]] = None,
        identity: bool = False,
        reply_fn: Optional[Callable[[Optional[bytes], bytes, bytes], None]] = None,
        clock: Callable[[], float] = time.monotonic,
        verify_blocks: int = 0,
    ):
        if role not in ("ctx", "gen"):
            raise ValueError(f"ReturnPathTransport role {role!r}")
        self.role = role
        self.cfg = config or ReturnPathConfig()
        self.instance_name = instance_name
        self.instance_rank = int(instance_rank)
        self.device_id = int(device_id)
        self._cuda = bool(cuda)
        self._identity = bool(identity)
        self._export_fn = export_fn
        self._import_fn = import_fn
        self._reply_fn = reply_fn
        self._clock = clock
        self._ctx_core = None
        self._gen_core = None
        self._lib = load(self._cuda)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # ``verify_blocks`` (KvRoundTripConfig.verify_blocks) != 0 turns on the destination-overlap check of every plan
        # and the content check of every return (``return_path_verify``; -1 hashes every block).
        self._verify = int(verify_blocks) != 0
        self._content_layout_fn: Optional[Callable[[], Any]] = None
        self._content_layout: Any = None
        self._content_errors_logged = 0
        self._host_hash_noted = False
        self._content_unexplained_logged = 0
        self._last_log = clock()
        self.counters: Dict[str, int] = collections.defaultdict(int)
        self._content_blocks = int(verify_blocks)
        self._fetching: set = set()  # GEN: (ctx instance, ctx rank) whose info fetch is running
        self._engine_failure_noted = False
        if role == "ctx":
            self._init_ctx(pool_ranges)
        else:
            self._init_gen(source_ranges)

    # ------------------------------------------------------------------------------------------------------
    # CTX side
    # ------------------------------------------------------------------------------------------------------

    def _init_ctx(self, pool_ranges: Sequence[Tuple[int, int]]) -> None:
        self._pool_ranges = [(int(b), int(s)) for b, s in pool_ranges]
        if not self._pool_ranges:
            raise ValueError("return path context role needs this rank's cache pool ranges")
        host = self.cfg.bind_host or _default_host()
        port = str(self.cfg.bind_port) if self.cfg.bind_port > 0 else "*"
        self.epoch = (time.time_ns() ^ (self.instance_rank << 48) ^ (os.getpid() << 20)) & (
            (1 << 64) - 1
        )
        self.native_ctx = NativeCtx(
            self._lib,
            f"tcp://{host}:{port}",
            self.cfg.reuse_after_s,
            self.cfg.poll_us,
            epoch=self.epoch,
            peer_dead_s=self.cfg.peer_dead_s,
            drain_s=self.cfg.write_window_s + 1.0,
        )
        self._dest: Dict[int, Any] = {}
        self._parked: Dict[int, List[_ParkedFlow]] = {}  # waiting for a destination
        self._busy: List[
            Tuple[bytes, bytes, float]
        ] = []  # READYs looked up BUSY, re-presented later
        # Flows whose destination is held but not ready (a slot's release or eviction copy still in flight).
        self._unready: List[Tuple[_ParkedFlow, int, Any]] = []
        # rid -> destination takes in progress (the rid is in flight for the core from before the take).
        self._taking: Dict[int, int] = {}
        # Destinations handed back without a grant (no flow waits for them any more), reported by ctx_poll.
        self._late: List[Tuple[int, CtxStatus, Any, str]] = []
        # rid -> (writer identity, flow) -> content check, hashed when the return is reported (VERIFY only).
        self._content: Dict[int, Dict[Tuple[bytes, int], FlowCheck]] = {}
        self._work: Deque[Tuple[str, int, Any]] = collections.deque()
        self._flags = _FLAG_DIRECT | (_FLAG_IDENTITY if self._identity else 0)
        self._info: Optional[bytes] = None
        self._thread = threading.Thread(
            target=self._ctx_run, name="kv-round-trip-return-ctx", daemon=True
        )
        self._thread.start()

    def local_info(self) -> bytes:
        """The payload a GEN rank needs to reach this CTX rank (endpoint, fabric handles of the pools)."""
        if self._info is None:
            handles = b""
            if not self._identity:
                export = self._export_fn
                if export is None:
                    from ..bounce.direct_store import export_pool_handles as export
                handles = export(self._pool_ranges)
            self._info = pack_info(
                self.epoch,
                self.instance_rank,
                self.native_ctx.endpoint,
                0,
                0,
                self._flags,
                handles,
            )
        return self._info

    def set_reply(self, reply_fn: Callable[[Optional[bytes], bytes, bytes], None]) -> None:
        """``reply_fn(send_id, msg_type, payload)`` answers a request that reached the CTX listener."""
        self._reply_fn = reply_fn

    def handle_message(
        self, msg_type: bytes, payload: bytes, send_id: Optional[bytes] = None
    ) -> bool:
        if self.role == "ctx" and msg_type == MSG_INFO_REQUEST:
            if self._reply_fn is not None:
                self._reply_fn(send_id, MSG_INFO, self.local_info())
            return True
        return False

    def ctx_destination_ready(self, rid: int, dest: Any) -> None:
        with self._lock:
            self._work.append(("dest", rid, dest))
        self.native_ctx.wake()

    def ctx_reject(self, rid: int, reason: str) -> None:
        with self._lock:
            self._work.append(("reject", rid, reason))
        self.native_ctx.wake()

    def ctx_unpark(self, rid: int) -> bool:
        with self._lock:
            self._work.append(("unpark", rid, None))
        self.native_ctx.wake()
        return True

    def ctx_poll(self) -> List[Tuple[int, CtxStatus, Any, str]]:
        with self._lock:
            out, self._late = self._late, []
        for rid, status, detail in self.native_ctx.poll():
            with self._lock:
                dest = self._dest.pop(rid, None)
                checks = self._content.pop(rid, None) if self._verify else None
            if dest is None:
                self.counters["poll_untracked"] += 1
                continue
            st = CtxStatus.DONE if status == 1 else CtxStatus.FAILED
            if checks and st is CtxStatus.DONE:
                bad = self._content_bad(rid, checks)
                if bad:
                    st, detail = CtxStatus.FAILED, bad
            self.counters[
                "ctx_done" if st is CtxStatus.DONE else f"ctx_failed_{detail or 'other'}"
            ] += 1
            out.append((rid, st, dest, detail))
        self._maybe_log()
        return out

    def ctx_abort(self, rid: int) -> None:
        with self._lock:
            parked = self._parked.pop(rid, [])
            self._busy = [b for b in self._busy if self._busy_rid(b) != rid]
            unready = [u for u in self._unready if u[1] == rid]
            self._unready = [u for u in self._unready if u[1] != rid]
            self._content.pop(rid, None)
        try:
            for p in parked:
                self.native_ctx.answer(
                    p.ident, rid, p.flow, self.instance_rank, int(Answer.DROPPED)
                )
            for p, _rid, _dest in unready:
                # The destination is held: report it FAILED through the engine (nothing was granted).
                self._plan_fail(p, rid)
            self.native_ctx.abort(rid)
        except ReturnPathEngineError as e:
            self._engine_error("aborting a return", e)
        if not self.native_ctx.alive():
            self._engine_down(rid)

    def ctx_inflight(self, rid: int) -> bool:
        with self._lock:
            if rid in self._parked or rid in self._dest or rid in self._taking:
                return True
            if any(u[1] == rid for u in self._unready):
                return True
        return self.native_ctx.inflight(rid)

    @staticmethod
    def _busy_rid(item: Tuple[bytes, bytes, float]) -> int:
        try:
            return int(unpack_ready(item[1])["rid"])
        except (ValueError, struct.error):
            return -1

    def _bind_device(self) -> None:
        """Make the rank's device current on this thread: a worker allocation (KVCMv2 slot allocation with
        eviction and migration) and the destination ready-event queries run here."""
        if not self._cuda:
            return
        import torch

        torch.cuda.set_device(self.device_id)

    def _note_engine_failure(self) -> None:
        """Once per transport: the engine stopped; KV round trip returns on this rank end from now on."""
        if self._engine_failure_noted:
            return
        self._engine_failure_noted = True
        self.counters["engine_failed"] = 1
        _log_error(
            f"[kv-round-trip-return] {self.role} rank {self.instance_rank}: engine stopped "
            f"({last_error(self._lib)}); KV round trip returns on this rank are dropped from now on"
        )

    def _engine_error(self, where: str, e: BaseException) -> None:
        self.counters["engine_errors"] += 1
        n = self.counters["engine_errors"]
        if n <= 8 or n & (n - 1) == 0:
            _log_error(
                f"[kv-round-trip-return] {self.role} rank {self.instance_rank}: {where} failed: {e}"
            )

    def _engine_down(self, rid: int) -> None:
        """CTX, engine stopped: a destination the engine holds nothing of (not in flight there) goes back to
        the core; one with a granted flow stays held, since a writer may still store into it."""
        self._note_engine_failure()
        if self.native_ctx.inflight(rid):
            return
        with self._lock:
            dest = self._dest.pop(rid, None)
            if dest is not None:
                self._late.append((rid, CtxStatus.FAILED, dest, "engine"))
                self.counters["engine_dests_back"] += 1

    def _thread_error(self, where: str, e: BaseException) -> None:
        self.counters["ctx_thread_errors"] += 1
        n = self.counters["ctx_thread_errors"]
        if n <= 8 or n & (n - 1) == 0:
            _log(
                f"[kv-round-trip-return] ctx rank {self.instance_rank}: {where} failed ({n} errors so far): {e!r}"
            )

    def _ctx_run(self) -> None:
        try:
            self._bind_device()
        except (RuntimeError, AssertionError, ImportError) as e:
            self._thread_error("binding the device", e)
        while not self._stop.is_set():
            # One failed item fails its own flow only; a thread that died would leave every later return on
            # this rank unanswered. Each handler below guards its own items; this guard keeps the loop alive
            # for anything they let through.
            try:
                self._ctx_iteration()
            except Exception as e:  # noqa: BLE001 - see above
                self._thread_error("the loop", e)
                self._stop.wait(0.001)

    def _peer_events(self) -> None:
        """CTX: GEN sessions the engine dropped (silent, restarted, a new session): the core ends their
        records."""
        events = getattr(self.native_ctx, "peer_events", None)
        for instance, rank, reason in events() if events is not None else ():
            self.counters[f"gen_sessions_dropped_{reason}"] += 1
            _log(
                f"[kv-round-trip-return] ctx rank {self.instance_rank}: generation {instance} rank {rank} gone "
                f"({reason}); its returns are dropped"
            )
            gone = getattr(self._ctx_core, "ctx_peer_gone", None)
            if gone is not None:
                gone(instance, rank, reason)

    def _ctx_iteration(self) -> None:
        if not self._engine_failure_noted and not self.native_ctx.alive():
            self._note_engine_failure()
        self._peer_events()
        with self._lock:
            work = list(self._work)
            self._work.clear()
            retry_busy = bool(self._busy)
            unready, self._unready = self._unready, []
        for kind, rid, arg in work:
            if kind == "dest":
                self._on_dest(rid, arg)
            elif kind == "unpark":
                self._on_unpark(rid)
            else:
                self._on_reject(rid)
        for p, rid, dest in unready:
            self._plan_guarded(p, rid, dest)
        if retry_busy:
            with self._lock:
                busy, self._busy = self._busy, []
            for ident, payload, _t in busy:
                self._on_ready(ident, payload)
        with self._lock:
            waiting = bool(self._busy) or bool(self._unready)
        ev = self.native_ctx.next_event(1 if waiting else 200)
        if ev is not None:
            self._on_ready(*ev)
            # drain what is already queued without waiting
            while True:
                ev = self.native_ctx.next_event(0)
                if ev is None:
                    break
                self._on_ready(*ev)

    def _fail_flow(
        self, ident: bytes, rid: int, flow: int, gen_rank: int, view: Any, where: str, e: Exception
    ) -> None:
        """A handler failed for one flow: answer its writer so the generation side frees its pages, and make
        sure the destination and the record go back to the core."""
        self._thread_error(where, e)
        try:
            with self._lock:
                parked = self._parked.get(rid)
                if parked is not None:
                    parked[:] = [q for q in parked if not (q.ident == ident and q.flow == flow)]
                    if not parked:
                        self._parked.pop(rid, None)
                held = rid in self._dest
            if held and isinstance(view, AwayView):
                # The engine answers DROPPED and reports the request FAILED once its other flows are final,
                # which gives the destination back to the core.
                self._plan_fail(_ParkedFlow(ident, flow, gen_rank, view, self._clock()), rid)
                return
            self.native_ctx.answer(ident, rid, flow, self.instance_rank, int(Answer.DROPPED))
            self.counters["ctx_error_drops"] += 1
            core = self._ctx_core
            if core is not None:
                # Abandons the chain once nothing writes it (aborts the other flows, then fences).
                core.ctx_transport_error(rid, "return_path_ctx_error")
        except Exception as e2:  # noqa: BLE001 - the thread must survive its own error path
            self._thread_error("failing a flow", e2)

    def _plan_guarded(self, p: _ParkedFlow, rid: int, dest: Any) -> None:
        try:
            self._plan(p, rid, dest)
        except Exception as e:  # noqa: BLE001 - one flow fails, the thread survives
            self._fail_flow(p.ident, rid, p.flow, p.gen_rank, p.view, "planning a return", e)

    def _on_ready(self, ident: bytes, payload: bytes) -> None:
        try:
            r = unpack_ready(payload)
            flow, epoch = _FLOW_TAIL.unpack_from(r["tail"], 0)
        except (ValueError, struct.error):
            self.counters["ready_malformed"] += 1
            return
        rid = int(r["rid"])
        if epoch != self.epoch:
            # Meant for another process at this endpoint: its writer would translate through that process's
            # imports. Answered without a lookup, so nothing of this rank is touched.
            self.counters["stale_epoch_ready"] += 1
            self.native_ctx.answer(ident, rid, flow, self.instance_rank, int(Answer.DROPPED))
            return
        state = {"view": None}
        try:
            self._serve_ready(ident, payload, rid, flow, r, state)
        except Exception as e:  # noqa: BLE001 - one flow fails, the thread survives
            self._fail_flow(
                ident, rid, flow, int(r["gen_rank"]), state["view"], "serving a READY", e
            )

    def _serve_ready(
        self,
        ident: bytes,
        payload: bytes,
        rid: int,
        flow: int,
        r: Dict[str, Any],
        state: Dict[str, Any],
    ) -> None:
        core = self._ctx_core
        if core is None:
            self.native_ctx.answer(ident, rid, flow, self.instance_rank, int(Answer.NONE))
            return
        view = core.ctx_away_lookup(
            r["gen_instance"],
            rid,
            int(r["gen_rank"]),
            int(r["fa_digest"]),
            gen_deadline_ms=int(r["deadline_ms"]),
        )
        state["view"] = view
        if view is Lookup.NONE:
            self.counters["ready_none"] += 1
            self.native_ctx.answer(ident, rid, flow, self.instance_rank, int(Answer.NONE))
            return
        if view is Lookup.REJECT:
            self.counters["ready_reject"] += 1
            self.native_ctx.answer(ident, rid, flow, self.instance_rank, int(Answer.DROPPED))
            return
        if view is Lookup.BUSY:
            self.counters["ready_busy"] += 1
            with self._lock:
                self._busy.append((ident, payload, self._clock()))
            return
        parked = _ParkedFlow(ident, flow, int(r["gen_rank"]), view, self._clock())
        if self._verify:
            parked.content_tail = bytes(r["tail"][_FLOW_TAIL.size :])
        dest = self._take_dest(rid, view)
        if dest is None:
            with self._lock:
                first = rid not in self._parked
                self._parked.setdefault(rid, []).append(parked)
            if first:
                core.ctx_request_destination(rid, view.ordinals)
            self.counters["dest_wait"] += 1
            return
        self._plan(parked, rid, dest)

    def _take_dest(self, rid: int, view: AwayView) -> Any:
        with self._lock:
            dest = self._dest.get(rid)
            if dest is not None:
                return dest
            # In flight for the core from before the take (the take may hand out a destination).
            self._taking[rid] = self._taking.get(rid, 0) + 1
        try:
            # Slots whose ready event is pending are accepted (and a worker allocation may run): a remote writer
            # stores into them, so the flow is granted only once ``all_ready`` holds (``_plan``).
            dest = self._ctx_core.ctx_take_destination(
                rid, view.ordinals, False, bool(self._pool_ranges)
            )
            with self._lock:
                if dest is not None:
                    dest = self._dest.setdefault(rid, dest)
        finally:
            with self._lock:
                n = self._taking.get(rid, 0) - 1
                if n > 0:
                    self._taking[rid] = n
                else:
                    self._taking.pop(rid, None)
        return dest

    @staticmethod
    def _dest_ready(dest: Any) -> bool:
        ready = getattr(dest, "all_ready", None)
        return True if ready is None else bool(ready())

    def _on_dest(self, rid: int, dest: Any) -> None:
        with self._lock:
            parked = self._parked.pop(rid, [])
            held = self._dest.get(rid)
            if held is None and parked:
                held = self._dest[rid] = dest
            elif held is not dest:
                # Every flow that asked for it was answered (abort, reject) or another destination is held:
                # nothing will write this one, so it goes straight back to the core.
                self._late.append((rid, CtxStatus.FAILED, dest, "late_dest"))
                self.counters["late_dests"] += 1
        for p in parked:
            self._plan_guarded(p, rid, held)

    def _on_unpark(self, rid: int) -> None:
        """Plan the parked flows of ``rid`` on the destination a take already holds for it; nothing happens
        when no flow is parked or no destination is held (the flows keep waiting for ``ctx_destination_ready``
        or ``ctx_reject``)."""
        with self._lock:
            held = self._dest.get(rid)
            parked = self._parked.pop(rid, []) if held is not None else []
        for p in parked:
            self._plan_guarded(p, rid, held)
        self.counters["unparked"] += len(parked)

    def _on_reject(self, rid: int) -> None:
        with self._lock:
            parked = self._parked.pop(rid, [])
        for p in parked:
            self.native_ctx.answer(p.ident, rid, p.flow, self.instance_rank, int(Answer.DROPPED))
        self.counters["rejected"] += len(parked)

    def _plan_fail(self, p: _ParkedFlow, rid: int) -> None:
        self.counters["plan_failed"] += 1
        self.native_ctx.plan_fail(
            p.ident, rid, p.flow, self.instance_rank, max(1, int(p.view.num_writers))
        )

    def _plan(self, p: _ParkedFlow, rid: int, dest: Any) -> None:
        if not self.native_ctx.alive():
            self._engine_down(rid)
            return
        if not self._dest_ready(dest):
            with self._lock:
                self._unready.append((p, rid, dest))
            self.counters["dest_unready_waits"] += 1
            return
        try:
            meta = self._ctx_core.ctx_build_return_meta(rid, p.gen_rank, dest)
        except (KeyError, ValueError, NotImplementedError) as e:
            meta, err = None, e
        res = None
        if meta is not None:
            if self._verify:
                # Kept before the plan is queued: the engine may report the return before this returns.
                self._note_content(p, rid, meta)
            res = self.native_ctx.plan_async(
                p.ident,
                rid,
                p.flow,
                self.instance_rank,
                max(1, int(p.view.num_writers)),
                meta.src_ptrs,
                meta.dst_ptrs,
                meta.sizes,
                check_dst=self._verify,
            )
            err = "fragment arrays differ in length"
        if not res:
            _log(
                f"[kv-round-trip-return] ctx rank {self.instance_rank}: no plan for rid {rid} gen {p.gen_rank}: {err}"
            )
            self._plan_fail(p, rid)
            return
        self.counters["plans_queued"] += 1

    def _content_error(self, where: str, e: BaseException) -> None:
        self.counters["verify_content_errors"] += 1
        self._content_errors_logged += 1
        if self._content_errors_logged <= 8:
            _log(
                f"[kv-round-trip-return] {self.role} rank {self.instance_rank}: content check, {where}: {e!r}"
            )

    def _note_host_hash(self) -> None:
        """VERIFY: once this rank's device had no room for a hash batch, count and log it (once); its content
        hashes are then computed on the host (``return_path_verify``, "Cost")."""
        if self._host_hash_noted or not self._cuda or device_has_room(self.device_id):
            return
        self._host_hash_noted = True
        self.counters["verify_content_host_hash"] += 1
        _log(
            f"[kv-round-trip-return] {self.role} rank {self.instance_rank}: no device memory for the content hashes; "
            f"they are computed on the host from now on"
        )

    def _count(self, key: str, n: int) -> None:
        self.counters[key] += n

    def _note_content(self, p: _ParkedFlow, rid: int, meta: Any) -> None:
        """VERIFY: keep what the content check of this planned flow hashes once the return landed."""
        src, dst, sizes = meta.src_ptrs, meta.dst_ptrs, meta.sizes
        before = {k: self.counters[k] for k in _UNEXPLAINED}
        try:
            check = ctx_flow_check(p.content_tail, p.gen_rank, src, dst, sizes, self._count)
        except ValueError as e:
            self._content_error(f"rid {rid} gen {p.gen_rank}", e)
            return
        grew = [k for k in _UNEXPLAINED if self.counters[k] > before[k]]
        if grew and self._content_blocks < 0:
            self._content_unexplained_logged += 1
            if self._content_unexplained_logged <= 8:
                _log(
                    f"[kv-round-trip-return] ctx rank {self.instance_rank}: content check of rid {rid} gen "
                    f"{p.gen_rank} flow {p.flow} leaves bytes unchecked: {', '.join(grew)} "
                    f"(ordinals {[int(o) for o in list(meta.ordinals)[:8]]})"
                )
        if check is None:
            return
        with self._lock:
            self._content.setdefault(rid, {})[(p.ident, p.flow)] = check

    def _content_bad(self, rid: int, checks: Dict[Tuple[bytes, int], FlowCheck]) -> str:
        """VERIFY: hash the landed bytes of every checked flow of ``rid``. Returns the FAILED detail of the
        return: ``verify_content`` on any mismatch (logged), ``verify_content_error`` when a hash cannot be
        computed (counted ``verify_content_errors``), else ""."""
        bad_detail = ""
        device = self.device_id if self._cuda else None
        for (_ident, flow), check in checks.items():
            try:
                bad = ctx_mismatches(check, device)
            except (ValueError, RuntimeError, TypeError, OSError, ImportError) as e:
                self._content_error(f"rid {rid} gen {check.gen_rank}", e)
                bad_detail = bad_detail or "verify_content_error"
                continue
            self._note_host_hash()
            self.counters["verify_content_flows"] += 1
            self.counters["verify_content_entries"] += int(check.expect.size)
            self.counters["verify_content_bytes"] += int(check.size.sum())
            if bad.size:
                bad_detail = "verify_content"
                self.counters["verify_content_mismatch"] += 1
                _log(
                    f"[kv-round-trip-return] ctx rank {self.instance_rank}: content mismatch rid={rid} "
                    f"gen={check.gen_rank} flow={flow} ordinals={bad[:16].tolist()}"
                    f"{'...' if bad.size > 16 else ''}: the return is failed"
                )
        return bad_detail

    # ------------------------------------------------------------------------------------------------------
    # GEN side
    # ------------------------------------------------------------------------------------------------------

    def _init_gen(self, source_ranges: Sequence[Tuple[int, int]]) -> None:
        self.native_gen = NativeGen(
            self._lib,
            self.device_id if self._cuda else -1,
            self.cfg.ce_batch,
            self.cfg.stream_priority,
            self.cfg.poll_us,
            instance=self.instance_name,
            rank=self.instance_rank,
            heartbeat_s=self.cfg.heartbeat_s,
            peer_dead_s=self.cfg.peer_dead_s,
            window_s=self.cfg.write_window_s,
            copy_bound_s=self.cfg.copy_bound_s,
            stop_wait_s=self.cfg.stop_wait_s,
        )
        if source_ranges:
            self.native_gen.set_source_bounds([(int(b), int(s)) for b, s in source_ranges])
        # The live peer of each CTX rank, and every engine peer by id (a released one has its imports unmapped).
        self._peers: Dict[Tuple[str, int], _GenPeer] = {}
        self._peer_by_id: Dict[int, _GenPeer] = {}
        self._flow_ids = itertools.count(1)
        self._connects = itertools.count(1)
        self._ident_base = (
            f"return-path-gen-{socket.gethostname()}-{os.getpid()}-"
            f"{self.instance_rank}-{id(self) & 0xFFFFFF:x}"
        )
        self._thread = threading.Thread(
            target=self._gen_run, name="kv-round-trip-return-gen", daemon=True
        )
        self._thread.start()

    def connect_peer(self, ctx_instance: str, ctx_rank: int, info: bytes) -> bool:
        """Import one CTX rank's pools and connect the engine to it; False for a CTX without exported pools.

        The info of the process already connected (same epoch) changes nothing. The info of a new process (a
        new epoch) replaces the peer: the old one is retired in the engine, and its imports are unmapped once
        the engine released it.

        Once the transport is shutting down, nothing more is connected (False): an info fetch may answer after
        ``shutdown`` closed the engine. A connect that raced the shutdown past this check keeps its imports
        mapped until the process ends (the engine may hold the peer, and only its drain could tell)."""
        if self._stop.is_set():
            return False
        d = unpack_info(info)
        if not d["flags"] & _FLAG_DIRECT:
            self.counters["peer_without_pools"] += 1
            return False
        key = (ctx_instance, int(ctx_rank))
        with self._lock:
            old = self._peers.get(key)
        if old is not None and old.epoch == d["epoch"]:
            return True
        imported = None
        if d["flags"] & _FLAG_IDENTITY:
            # One address space: every CTX address is directly usable.
            ranges = [(0, (1 << 63) - 1, 0)]
        else:
            imp = self._import_fn
            if imp is None:
                from ..bounce.direct_store import PeerPools as imp
            imported = imp(d["handles"], self.device_id)
            ranges = list(
                zip(
                    imported._bases.tolist(),
                    (imported._ends - imported._bases).tolist(),
                    imported._local.tolist(),
                )
            )
        # One identity per connect: the CTX tells sessions apart by it.
        ident = f"{self._ident_base}-{ctx_instance}-{ctx_rank}-{next(self._connects)}".encode()
        try:
            peer_id = self.native_gen.add_peer(d["endpoint"], ident, ranges, d["epoch"])
        except ReturnPathEngineError:
            if imported is not None:
                imported.close()
            raise
        peer = _GenPeer(
            peer_id,
            ctx_instance,
            int(ctx_rank),
            d["epoch"],
            bool(d["flags"] & _FLAG_DIRECT),
            imported,
        )
        with self._lock:
            stopping = self._stop.is_set()
            if not stopping:
                old = self._peers.get(key)
                self._peers[key] = peer
                self._peer_by_id[peer_id] = peer
        if stopping:
            # ``shutdown`` may already have listed the peers it unmaps: this one's imports stay mapped.
            self.counters["exit_imports_kept"] += int(imported is not None)
            return False
        if old is not None:
            self.counters["peers_replaced"] += 1
            self.native_gen.retire_peer(old.peer_id)
        return True

    def has_peer(self, ctx_instance: str, ctx_rank: int) -> bool:
        """GEN: whether the CTX rank's return path info arrived (its returns can be served)."""
        with self._lock:
            return (ctx_instance, int(ctx_rank)) in self._peers

    def setup_peer(self, peer: PeerSetup) -> bool:
        """GEN: fetch the CTX rank's return path info over its listener endpoint in the background, unless it is
        connected or a fetch for it is running."""
        if self.role != "gen":
            return True
        key = (peer.peer_instance, int(peer.peer_rank))
        with self._lock:
            if key in self._peers or key in self._fetching:
                return True
            self._fetching.add(key)
        threading.Thread(
            target=self._fetch_info, args=(peer,), name="kv-round-trip-return-info", daemon=True
        ).start()
        return True

    def _fetch_info(self, peer: PeerSetup) -> None:
        """Ask for the CTX rank's info until it answers or ``info_deadline_s`` passes. A CTX listener that is
        busy (pool mappings of a start-up burst of generation ranks) answers late; one socket stays open over
        the attempts, so a late answer to an earlier request is taken, and the request is sent again every
        ``info_attempt_s``. On failure the next receive that names the rank starts a new fetch."""
        key = (peer.peer_instance, int(peer.peer_rank))
        connected = False
        try:
            import zmq

            ctx = zmq.Context.instance()
            sock = ctx.socket(zmq.DEALER)
            sock.setsockopt(zmq.LINGER, 0)
            try:
                sock.connect(peer.endpoint)
                deadline = self._clock() + self.cfg.info_deadline_s
                attempt_ms = max(1, int(1e3 * self.cfg.info_attempt_s))
                attempts = 0
                while not connected and not self._stop.is_set():
                    wait_ms = min(attempt_ms, int(1e3 * (deadline - self._clock())))
                    if wait_ms <= 0:
                        break
                    if attempts:
                        self.counters["info_retries"] += 1
                    attempts += 1
                    sock.send_multipart([MSG_INFO_REQUEST, b""])
                    while wait_ms > 0 and sock.poll(wait_ms):
                        frames = sock.recv_multipart()
                        if frames and frames[0] == MSG_INFO:
                            connected = self.connect_peer(
                                peer.peer_instance, peer.peer_rank, frames[-1]
                            )
                            break
                        wait_ms = min(attempt_ms, int(1e3 * (deadline - self._clock())))
                if attempts > 1 and connected:
                    _log(
                        f"[kv-round-trip-return] gen rank {self.instance_rank}: info from {peer.endpoint} "
                        f"after {attempts} requests"
                    )
            finally:
                sock.close()
        except Exception as e:  # noqa: BLE001 - any failure leaves the peer unconnected; returns are dropped
            _log(
                f"[kv-round-trip-return] gen rank {self.instance_rank}: info from {peer.endpoint} failed: {e}"
            )
        finally:
            with self._lock:
                self._fetching.discard(key)
        if not connected:
            self.counters["info_failed"] += 1

    def set_content_layout(self, layout_fn: Callable[[], Any]) -> None:
        """GEN, VERIFY: ``layout_fn()`` returns this rank's full-attention pool layout
        (``return_path_verify.PoolLayout``, as ``Sender.round_trip_fa_pool_layout``), or None while it is not known; the
        content hashes need it."""
        self._content_layout_fn = layout_fn

    def _content_tail(self, req: ReturnRequest) -> bytes:
        """VERIFY: the READY tail block with the hashes of the sampled blocks (empty when none)."""
        if self._content_blocks == 0:
            return b""
        if self._content_layout is None and self._content_layout_fn is not None:
            try:
                self._content_layout = self._content_layout_fn()
            except (KeyError, ValueError, IndexError, AttributeError, TypeError) as e:
                self._content_error("reading the pool layout", e)
        if self._content_layout is None:
            self.counters["verify_content_no_layout"] += 1
            return b""
        # An early READY hashes the last prompt block only when no later decode step writes it.
        include_last = not req.early or req.last_block_stable
        try:
            tail = gen_tail(
                self._content_layout,
                req.fa_page_indices,
                req.n_prompt_blocks,
                self._content_blocks,
                self.device_id if self._cuda else None,
                include_last=include_last,
            )
        except (ValueError, RuntimeError, TypeError, OSError, ImportError) as e:
            self._content_error(f"rid {req.rid}", e)
            return b""
        self._note_host_hash()
        self.counters["verify_content_sent" if tail else "verify_content_unsampled"] += 1
        if tail and not include_last:
            self.counters["verify_content_last_block_unhashed"] += 1
        return tail

    def gen_submit(self, req: ReturnRequest) -> None:
        if not self.native_gen.alive():
            self._note_engine_failure()
            for cp in req.ctx_peers:
                self.counters["engine_drops"] += 1
                if self._gen_core is not None:
                    self._gen_core.gen_answer(req.rid, cp.instance_rank, Answer.DROPPED)
            return
        content = self._content_tail(req) if self._verify else b""
        for cp in req.ctx_peers:
            with self._lock:
                peer = self._peers.get((cp.instance_name, int(cp.instance_rank)))
            if peer is None:
                self.counters["no_peer"] += 1
                if self._gen_core is not None:
                    self._gen_core.gen_answer(req.rid, cp.instance_rank, Answer.DROPPED)
                continue
            flow = next(self._flow_ids)
            payload = pack_ready(
                req.rid,
                req.gen_rank,
                req.n_prompt_tokens,
                req.last_block_valid,
                req.fa_digest,
                req.gen_instance,
                "",
                _FLOW_TAIL.pack(flow, peer.epoch) + content,
                deadline_ms=req.deadline_ms,
            )
            try:
                self.native_gen.submit(req.rid, peer.peer_id, flow, payload)
            except ReturnPathEngineError as e:
                self._engine_error(f"submitting rid {req.rid}", e)
                if self._gen_core is not None:
                    self._gen_core.gen_answer(req.rid, cp.instance_rank, Answer.DROPPED)
                continue
            self.counters["flows_submitted"] += 1

    def gen_abort(self, rid: int) -> None:
        try:
            self.native_gen.abort(rid)
        except ReturnPathEngineError as e:
            self._engine_error(f"aborting rid {rid}", e)
        self.counters["gen_aborts"] += 1

    def gen_inflight(self, rid: int) -> bool:
        """GEN: whether a flow of the request is not finished (unanswered, or aborted with copies pending)."""
        return self.native_gen.inflight(rid)

    def _gen_peer_events(self) -> None:
        """GEN: a dead peer is forgotten (its returns are dropped; the next receive that names its CTX rank
        fetches the info again); a released one has its imports unmapped."""
        try:
            events = self.native_gen.peer_events()
        except ReturnPathEngineError as e:
            self._engine_error("reading peer events", e)
            return
        for peer_id, kind, reason in events:
            with self._lock:
                peer = self._peer_by_id.get(peer_id)
                if peer is None:
                    continue
                key = (peer.ctx_instance, peer.ctx_rank)
                imported = None
                if kind == PEER_DEAD:
                    if self._peers.get(key) is peer:
                        del self._peers[key]
                else:
                    # The peer stays known by id: an answer the engine queued before the release still maps
                    # to its CTX rank.
                    imported, peer.imported = peer.imported, None
            if kind == PEER_DEAD:
                self.counters[f"peers_dead_{reason}"] += 1
                _log(
                    f"[kv-round-trip-return] gen rank {self.instance_rank}: context {key[0]} rank {key[1]} gone "
                    f"({reason}); its returns are dropped"
                )
            else:
                self.counters["peers_released"] += 1
                if imported is not None:
                    imported.close()

    def _gen_run(self) -> None:
        while not self._stop.is_set():
            try:
                n = self.native_gen.wait(200)
            except ReturnPathEngineError as e:
                self._engine_error("waiting for answers", e)
                n = 0
                self._stop.wait(0.01)
            if not self._engine_failure_noted and not self.native_gen.alive():
                self._note_engine_failure()
            self._gen_peer_events()
            if n <= 0:
                self._maybe_log()
                continue
            done = self.native_gen.poll()
            core = self._gen_core
            for rid, peer_id, answer in done:
                with self._lock:
                    peer = self._peer_by_id.get(peer_id)
                self.counters[f"answers_{Answer(answer).name.lower()}"] += 1
                if core is not None and peer is not None:
                    core.gen_answer(rid, peer.ctx_rank, Answer(answer))
            self._maybe_log()

    # ------------------------------------------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        out: Dict[str, Any] = dict(self.counters)
        if self.role == "gen":
            out.update({f"gen_{k}": v for k, v in self.native_gen.stats().items()})
        else:
            out.update({f"ctx_{k}": v for k, v in self.native_ctx.stats().items()})
        return out

    def _maybe_log(self) -> None:
        now = self._clock()
        if now - self._last_log < self.cfg.stats_s:
            return
        self._last_log = now
        s = self.stats()
        keys = sorted(s)
        _log(
            f"[kv-round-trip-return] {self.role} rank {self.instance_rank}: "
            + " ".join(
                f"{k}={s[k]:.6g}" if isinstance(s[k], float) else f"{k}={s[k]}" for k in keys
            )
        )

    def shutdown(self) -> None:
        self._stop.set()
        if self.role == "ctx":
            self.native_ctx.wake()
        else:
            self.native_gen.wake()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self.role == "ctx":
            self.native_ctx.close()
        else:
            # The engine's exit drain (GEN_GONE, sockets lingering, the copy stream waited for) runs in close.
            drained = self.native_gen.close()
            with self._lock:
                peers = list(self._peer_by_id.values())
                self._peer_by_id.clear()
                self._peers.clear()
            if not drained:
                # A copy may still read through the imports: they stay mapped until the process ends (the
                # engine's watchdog still bounds it).
                self.counters["exit_imports_kept"] += sum(p.imported is not None for p in peers)
                _log(
                    f"[kv-round-trip-return] GEN rank {self.instance_rank}: the engine did not drain at exit; the "
                    "imported pools stay mapped"
                )
                return
            for p in peers:
                if p.imported is not None:
                    p.imported.close()

    def ctx_gone(self) -> None:
        if self.role == "ctx":
            try:
                self.native_ctx.announce_gone()
            except ReturnPathEngineError as e:
                self._engine_error("announcing the exit", e)


# The counters of each role side the core's summary line carries (``ReturnPathProcessTransport.summary_fields``).
_CTX_SUMMARY_KEYS = (
    "ctx_flows",
    "ctx_groups_done",
    "ctx_groups_failed",
    "ctx_in_doubt",
    "ctx_failed",
    "ctx_orphans",
    "ctx_sessions_dropped",
    "ctx_late_plans",
    "ctx_aborted_plans",
    "ctx_gen_gone",
    "ctx_exit_live_flows",
    "verify_content_flows",
    "verify_content_mismatch",
    "verify_content_errors",
    "verify_content_no_tail",
    "verify_content_partial",
    "verify_content_last_block_flows",
    "verify_content_uncovered_last_block",
    "verify_content_uncovered",
    "verify_content_unentered_flows",
)
# CTX content-check counters that mean bytes of a flow are not checked for a reason the check does not explain
# (``return_path_verify``, "Accounting"): the first flows that raise one are logged.
_UNEXPLAINED = (
    "verify_content_partial",
    "verify_content_uncovered",
    "verify_content_unentered_flows",
)
_GEN_SUMMARY_KEYS = (
    "flows_submitted",
    "gen_flows_done",
    "gen_copy_failures",
    "gen_in_doubt",
    "gen_failed",
    "gen_late_credits",
    "gen_ack_while_pending",
    "gen_peers_dead",
    "gen_exit_drained",
    "exit_imports_kept",
    "no_peer",
    "info_failed",
    "verify_content_sent",
    "verify_content_last_block_unhashed",
)


def _summary_value(v: Any) -> str:
    """A summary-line value: counts in full (a summary-line check parses them), other numbers to six digits."""
    return f"{v:.6g}" if isinstance(v, float) else str(v)


class ReturnPathProcessTransport(ReturnTransport):
    """The return path transport of one executor process (``KvRoundTripConfig.return_path`` ``return_path``).

    A process learns its role from its first request, so the two role transports are built on demand: the
    context role at ``ctx_activate`` (first context-only request) or at the first info request a generation
    rank sends, the generation role when the generation core first tracks a receive (``gen_note_peers``). The
    engine library is built (or found) at construction, before the server takes requests.

    Context role: exports this rank's cache pools through the same fabric export the forward direct store uses
    (no context memory of its own). Info requests are answered in line on the context Sender's listener
    (``sender.round_trip_reply``).

    Generation role: copies are only issued from this rank's own cache pools; the information of each context
    rank is fetched in the background as soon as a tracked receive names it, seconds before its READY.
    """

    name = "return_path"
    remote_writer = True

    def __init__(
        self,
        *,
        instance_name: str,
        instance_rank: int,
        device_id: int,
        sender: Any = None,
        return_path_config: Optional[ReturnPathConfig] = None,
        cuda: bool = True,
        role_factory: Optional[Callable[..., ReturnPathTransport]] = None,
        verify_blocks: int = 0,
        ctx_unavailable: Optional[str] = None,
    ):
        self.cfg = return_path_config or ReturnPathConfig()
        self._verify_blocks = int(verify_blocks)
        self.instance_name = instance_name
        self.instance_rank = int(instance_rank)
        self.device_id = int(device_id)
        self._sender = sender
        self._cuda = bool(cuda)
        self._role_factory = role_factory or ReturnPathTransport
        self._ctx_core = None
        self._gen_core = None
        self._lock = threading.Lock()
        self._ctx: Optional[ReturnPathTransport] = None
        self._gen: Optional[ReturnPathTransport] = None
        self._ctx_failed = False
        self._gen_failed = False
        self._late: List[Tuple[int, CtxStatus, Any, str]] = []
        self._content_layout_fn: Optional[Callable[[], Any]] = None
        self._shut = False
        if role_factory is None:
            # Open and check the engine library at start-up, not on the executor at the first request.
            load(self._cuda)
        if ctx_unavailable is not None:
            self._ctx_failed = True
            _log_error(
                f"[kv-round-trip-return] context role of rank {self.instance_rank} not available, this rank serves its "
                f"context requests with KV round trip off: {ctx_unavailable}"
            )

    # ---- roles ----
    def _pool_ranges(self) -> List[Tuple[int, int]]:
        getter = getattr(self._sender, "round_trip_pool_ranges", None)
        return list(getter()) if getter is not None else []

    def _ctx_role(self) -> Optional[ReturnPathTransport]:
        with self._lock:
            if self._ctx is not None or self._ctx_failed or self._shut:
                return self._ctx
            try:
                pools = self._pool_ranges()
                if not pools:
                    raise ValueError(
                        "the return path context role needs this rank's cache pool ranges"
                    )
                reply = getattr(self._sender, "round_trip_reply", None)
                self._ctx = self._role_factory(
                    "ctx",
                    instance_name=self.instance_name,
                    instance_rank=self.instance_rank,
                    device_id=self.device_id,
                    config=self.cfg,
                    cuda=self._cuda,
                    pool_ranges=pools,
                    reply_fn=reply,
                    verify_blocks=self._verify_blocks,
                )
            except (RuntimeError, ValueError, OSError) as e:
                self._ctx_failed = True
                _log_error(
                    f"[kv-round-trip-return] context role of rank {self.instance_rank} not available, returns drop: "
                    f"{e!r}"
                )
                return None
            ctx = self._ctx
        ctx.bind(self._ctx_core, None)
        _log(
            f"[kv-round-trip-return] context role up: rank={self.instance_rank} pools={len(ctx._pool_ranges)} "
            f"endpoint={ctx.native_ctx.endpoint}"
        )
        return ctx

    def _gen_role(self) -> Optional[ReturnPathTransport]:
        with self._lock:
            if self._gen is not None or self._gen_failed or self._shut:
                return self._gen
            try:
                self._gen = self._role_factory(
                    "gen",
                    instance_name=self.instance_name,
                    instance_rank=self.instance_rank,
                    device_id=self.device_id,
                    config=self.cfg,
                    cuda=self._cuda,
                    source_ranges=self._pool_ranges(),
                    verify_blocks=self._verify_blocks,
                )
            except (RuntimeError, ValueError, OSError) as e:
                self._gen_failed = True
                _log_error(
                    f"[kv-round-trip-return] generation role of rank {self.instance_rank} not available, returns drop: "
                    f"{e!r}"
                )
                return None
            gen = self._gen
        gen.bind(None, self._gen_core)
        set_layout = getattr(gen, "set_content_layout", None)
        if self._content_layout_fn is not None and set_layout is not None:
            set_layout(self._content_layout_fn)
        _log(
            f"[kv-round-trip-return] generation role up: rank={self.instance_rank} ce_batch={self.cfg.ce_batch}"
        )
        return gen

    def bind(self, ctx_core: Any, gen_core: Any) -> None:
        super().bind(ctx_core, gen_core)
        if ctx_core is not None and self._ctx is not None:
            self._ctx.bind(ctx_core, None)
        if gen_core is not None and self._gen is not None:
            self._gen.bind(None, gen_core)

    def ctx_activate(self) -> bool:
        """Bring up the context role; False when it failed (``ctx_available`` is False from then on)."""
        return self._ctx_role() is not None

    def ctx_available(self) -> bool:
        """False once the context role failed to come up: no info request is answered, so no generation
        rank can connect and every READY would end as a drop. Not built yet counts as available: the role is
        built at the first context-only request, before any release."""
        return not self._ctx_failed

    def gen_note_peers(self, peers: Sequence[Any]) -> None:
        """A receive was tracked: fetch the return path information of every context rank it names that is not
        connected yet (a running fetch is not started again)."""
        if not peers:
            return
        gen = self._gen_role()
        if gen is None:
            return
        for peer in peers:
            if gen.has_peer(peer.instance_name, int(peer.instance_rank)):
                continue
            gen.setup_peer(
                PeerSetup(
                    peer_instance=peer.instance_name,
                    peer_rank=int(peer.instance_rank),
                    endpoint=peer.endpoint,
                    device_id=self.device_id,
                )
            )

    def set_content_layout(self, layout_fn: Callable[[], Any]) -> None:
        """VERIFY: the generation role's pool layout source (``ReturnPathTransport.set_content_layout``)."""
        self._content_layout_fn = layout_fn
        set_layout = getattr(self._gen, "set_content_layout", None)
        if set_layout is not None:
            set_layout(layout_fn)

    def gen_peers_ready(self, peers: Sequence[Any]) -> bool:
        """Whether a READY to every one of ``peers`` can be served; if not, the generation core drops the
        return and tells those context ranks, so their records end at once."""
        gen = self._gen
        if gen is None:
            return False
        return all(gen.has_peer(p.instance_name, int(p.instance_rank)) for p in peers)

    # ---- generation side ----
    def gen_submit(self, req: ReturnRequest) -> None:
        gen = self._gen_role()
        if gen is None:
            core = self._gen_core
            for cp in req.ctx_peers:
                if core is not None:
                    core.gen_answer(req.rid, cp.instance_rank, Answer.DROPPED)
            return
        gen.gen_submit(req)

    def gen_abort(self, rid: int) -> None:
        if self._gen is not None:
            self._gen.gen_abort(rid)

    def gen_inflight(self, rid: int) -> bool:
        """Only the generation role's own engine reads the generation pages of a return, so nothing is in
        flight without that role."""
        gen = self._gen
        return gen.gen_inflight(rid) if gen is not None else False

    # ---- context side ----
    def ctx_destination_ready(self, rid: int, dest: Any) -> None:
        ctx = self._ctx_role()
        if ctx is None:
            # Unreachable without a context role (no READY can be served); hand it back through ctx_poll.
            with self._lock:
                self._late.append((rid, CtxStatus.FAILED, dest, "no_context_role"))
            return
        ctx.ctx_destination_ready(rid, dest)

    def ctx_reject(self, rid: int, reason: str) -> None:
        if self._ctx is not None:
            self._ctx.ctx_reject(rid, reason)

    def ctx_unpark(self, rid: int) -> bool:
        ctx = self._ctx
        return ctx.ctx_unpark(rid) if ctx is not None else False

    def ctx_poll(self) -> List[Tuple[int, CtxStatus, Any, str]]:
        with self._lock:
            out, self._late = self._late, []
        if self._ctx is not None:
            out.extend(self._ctx.ctx_poll())
        return out

    def ctx_abort(self, rid: int) -> None:
        if self._ctx is not None:
            self._ctx.ctx_abort(rid)

    def ctx_gone(self) -> None:
        if self._ctx is not None:
            self._ctx.ctx_gone()

    def ctx_inflight(self, rid: int) -> bool:
        return self._ctx.ctx_inflight(rid) if self._ctx is not None else False

    def handle_message(
        self, msg_type: bytes, payload: bytes, send_id: Optional[bytes] = None
    ) -> bool:
        if msg_type != MSG_INFO_REQUEST:
            return False
        ctx = self._ctx_role()
        if ctx is None:
            return True  # no answer: the generation rank's fetch times out and its returns drop
        return ctx.handle_message(msg_type, payload, send_id)

    # ---- summary ----
    def summary_fields(self, role: str) -> str:
        """The summary counters of this process's return path ``role`` side (``ctx`` / ``gen``) for that core's summary
        line: flows and their outcomes, copies in doubt or failed, and the content check (VERIFY)."""
        t = self._ctx if role == "ctx" else self._gen
        if t is None:
            return f"return_path_{role}=off"
        s = t.stats()
        keys = _CTX_SUMMARY_KEYS if role == "ctx" else _GEN_SUMMARY_KEYS
        return " ".join(f"{k}={_summary_value(s.get(k, 0))}" for k in keys)

    def shutdown(self) -> None:
        with self._lock:
            self._shut = True
            roles = [t for t in (self._ctx, self._gen) if t is not None]
        for t in roles:
            t.shutdown()


def create_return_path_transport(
    *,
    config: Any = None,
    kv_cache_manager: Any = None,
    transfer_worker: Any = None,
    wire: Any = None,
    instance_name: str = "",
    instance_rank: int = 0,
    device_id: Optional[int] = None,
    **_unused: Any,
) -> ReturnPathProcessTransport:
    """Factory of the per-process return path transport (``KvRoundTripConfig.return_path`` ``return_path``), built at
    executor start.

    A rank whose cache pools cannot be exported over the fabric keeps its generation role: only the
    context role needs exported pools, so that role is marked failed at start (one ERROR line) and the
    rank serves its context requests with KV round trip off (``ctx_role_failed=1``).

    Raises:
        ReturnPathLoadError: the engine library is missing, does not load or is not this tree's build.
    """
    if device_id is None:
        import torch

        device_id = torch.cuda.current_device()
    sender = getattr(transfer_worker, "round_trip_sender", None)
    ctx_unavailable: Optional[str] = None
    try:
        check_pools_exportable(sender)
    except RuntimeError as e:
        ctx_unavailable = str(e)
    return ReturnPathProcessTransport(
        ctx_unavailable=ctx_unavailable,
        instance_name=instance_name,
        instance_rank=instance_rank,
        device_id=int(device_id),
        sender=sender,
        return_path_config=ReturnPathConfig.from_kv_round_trip(config),
        verify_blocks=int(getattr(config, "verify_blocks", 0) or 0),
    )


def check_pools_exportable(
    sender: Any, export_fn: Optional[Callable[[Sequence[Tuple[int, int]]], bytes]] = None
) -> None:
    """Start-up check: this rank's cache pools can be exported over the fabric, as the context role does at
    its first context request. It runs on every KV round trip server, generation-only servers included (a server learns
    its role from its first request, and any KV round trip server may become a context server). The factory
    turns a failure into a context role that is marked failed; the generation role needs no export. It
    needs fabric-capable pool memory, which KVCacheManagerV2 allocates when the device supports it, laid out
    in at least three equal chunks per range; it does not depend on
    ``TRTLLM_KV_BOUNCE_DIRECT_STORE``, which only turns on the forward direct store.

    Raises:
        RuntimeError: the sender has no pool ranges, or exporting them failed.
    """
    getter = getattr(sender, "round_trip_pool_ranges", None)
    ranges = list(getter()) if getter is not None else []
    if not ranges:
        raise RuntimeError(
            "TRTLLM_KV_ROUND_TRIP=1 requires the cache pool ranges of the Python cache transceiver's sender "
            "(none on this rank)"
        )
    if export_fn is None:
        from ..bounce.direct_store import export_pool_handles as export_fn
    try:
        export_fn(ranges)
    except (RuntimeError, ValueError, OSError) as e:
        raise RuntimeError(
            "TRTLLM_KV_ROUND_TRIP=1 requires cache pools exportable over the NVLink fabric (MNNVL / IMEX); "
            f"exporting this rank's {len(ranges)} pool range(s) failed: {e!r}"
        ) from e


register_transport("return_path", create_return_path_transport)
