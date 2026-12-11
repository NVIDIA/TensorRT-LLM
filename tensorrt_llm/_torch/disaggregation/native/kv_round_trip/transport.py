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
"""The return transport interface and the in-process loopback transport.

A transport moves a parked request's prompt FA pages from the generation side back into a destination the
context core hands out. Rules every transport follows:

- No transport call blocks an executor loop; copies run on the transport's own threads and streams.
- One destination per (request, context rank) is shared by every generation rank of the overlap. A
  transport reports ``CtxStatus.DONE`` for a request only when every expected writer / pull of that
  destination is complete, and ``CtxStatus.FAILED`` only once every one of them has quiesced, or (detail
  ``"unfenced"``: a writer stopped answering) once the lifetime bound of its writers has passed, so that no
  store of them can land any more; the core reuses a reported destination at once. A destination that is
  never reported is reused by the core's own timer (``KvRoundTripConfig.reuse_after_s`` after the last READY that saw
  it), and a report that comes after that is ignored.
- ``gen_inflight(rid)`` is False only when no copy of the return can still read the generation pages; a
  transport that cannot tell answers True, and the generation side then waits for the context side's fence.
- A transport never frees generation pages, never reuses a destination and never lands: the cores do.
- ``ctx_inflight(rid)`` is True from the moment the transport takes a destination (``ctx_take_destination``)
  or is handed one (``ctx_destination_ready``) until it has reported that destination through ``ctx_poll``.
  The context core reuses a destination only after that report or while ``ctx_inflight`` is False, so a
  transport sets its in-flight state before it calls ``ctx_take_destination`` (it may clear it when the take
  returns None).
- Once a request's returns are stopping (``ctx_abort``, a DROP / ABORT, a rejected digest) the core refuses
  every further lookup (``Lookup.REJECT``) and take, so no new writer starts on its destination.
- A transport answers each generation rank through ``gen_core.gen_answer`` (in process) or the core wire
  message ``KV_ROUND_TRIP_RETURN_ANSWER`` (out of process); a READY looked up as ``Lookup.BUSY`` is re-presented later.

The core owns the DROP / ABORT / FENCED messages (fences of non-park frees and of deadlines), so every
transport inherits them.
"""

import abc
import collections
import dataclasses
import importlib
import threading
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from .records import Answer, AwayView, CtxStatus, Lookup, ReturnRequest


@dataclasses.dataclass(frozen=True)
class PeerSetup:
    """One context-generation instance pair a transport may prepare (handle export / import, regions)."""

    peer_instance: str
    peer_rank: int
    endpoint: str
    device_id: Optional[int] = None


class ReturnTransport(abc.ABC):
    """Base class of the return paths (``return_path``, and the in-process ``loopback`` of the tests)."""

    name: str = "abstract"
    # The generation side stores into context memory: reserve takes need completed slots.
    remote_writer: bool = False

    def bind(self, ctx_core: Any, gen_core: Any) -> None:
        """Called once per core with the thread-safe core API objects (either may be None)."""
        self._ctx_core = ctx_core if ctx_core is not None else getattr(self, "_ctx_core", None)
        self._gen_core = gen_core if gen_core is not None else getattr(self, "_gen_core", None)

    def setup_peer(self, peer: PeerSetup) -> bool:
        """Prepare one peer pair; False turns KV round trip off for it (no release, no park)."""
        return True

    # ---- generation side (executor thread) ----
    @abc.abstractmethod
    def gen_submit(self, req: ReturnRequest) -> None:
        """Non-blocking: announce the parked request (READY, or the transport's own protocol)."""

    def gen_abort(self, rid: int) -> None:
        """The generation deadline passed; the core sends KV_ROUND_TRIP_RETURN_ABORT itself."""

    def gen_inflight(self, rid: int) -> bool:
        """Any thread: whether a copy of the return may still read the request's generation pages.

        Only a transport whose generation side issues every copy of a return itself (``remote_writer``)
        can tell; such a transport answers from its own engine. The base answers True: the generation core
        then waits for every context rank's fence before it reuses the pages.
        """
        return True

    # ---- context side ----
    @abc.abstractmethod
    def ctx_destination_ready(self, rid: int, dest: Any) -> None:
        """Executor thread, enqueue only: the destination a ``ctx_request_destination`` asked for."""

    @abc.abstractmethod
    def ctx_reject(self, rid: int, reason: str) -> None:
        """Executor thread: no destination can be obtained; answer DROPPED to the waiting writers."""

    def ctx_available(self) -> bool:
        """Any thread: whether this rank can serve READYs. False only once the context side of the transport
        failed to come up; the context core then keeps every copy (``no_return_path``) instead of releasing
        chains that could only come back as drops. The base is always available."""
        return True

    def ctx_unpark(self, rid: int) -> bool:
        """Executor thread, enqueue only: writers of ``rid`` that wait for a destination while a transport take
        already installed one start on that one (``dest_wait_ms``). Returns whether this transport
        parks writers apart from a take; the base serves every waiting writer of a take itself."""
        return False

    @abc.abstractmethod
    def ctx_poll(self) -> List[Tuple[int, CtxStatus, Any, str]]:
        """Executor thread, non-blocking: ``(rid, status, dest, detail)`` of finished returns."""

    @abc.abstractmethod
    def ctx_abort(self, rid: int) -> None:
        """Reset / shutdown / TTL / ABORT / DROP: stop the request's copies; FAILED follows via ctx_poll once
        quiesced (nothing follows when nothing was in flight)."""

    @abc.abstractmethod
    def ctx_inflight(self, rid: int) -> bool:
        """Any thread: whether a copy of the request may still read the generation pages or write the
        destination on this context rank. True from the take or delivery of a destination until the
        transport reported it through ``ctx_poll``."""

    def handle_message(
        self, msg_type: bytes, payload: bytes, send_id: Optional[bytes] = None
    ) -> bool:
        """A transport-owned wire message reached a listener; returns whether it was consumed."""
        return False

    def ctx_gone(self) -> None:
        """Executor thread, context shutdown after the exit fences: tell the generation peers that this process
        is leaving, so that they drop the returns they have not copied yet. The base has no peers to tell."""

    # Optional hooks the runtime and the context core look up with ``getattr``:
    # - ``ctx_activate() -> Optional[bool]``: the process served its first context-only request (start worker
    #   threads); False when the context side could not come up (``ctx_available`` is False from then on);
    # - ``summary_fields(role) -> str``: the transport's summary counters of its ``ctx`` or ``gen`` side, appended
    #   to that core's summary line.

    def shutdown(self) -> None:
        pass


# ---------------------------------------------------------------------------------------------------------
# LoopbackTransport (tests): context and generation cores in one process.
# ---------------------------------------------------------------------------------------------------------

CopyFn = Callable[
    [int, int, int, AwayView, Any], None
]  # (rid, ctx_rank, gen_rank, view, dest) -> None


class LoopbackTransport(ReturnTransport):
    """In-process transport for tests. Context cores and generation cores register by instance rank.

    ``pump()`` processes queued work on the calling thread, which makes tests deterministic; ``start()`` runs
    the same loop on a ``loopback-ctx`` thread. Fault injection is by constructor argument only:
    ``fail_copy_every`` (every n-th copy fails), ``drop_ready_every`` (every n-th READY is lost),
    ``never_answer`` (generation ranks get no answer), ``duplicate_ready`` (every READY is delivered twice),
    ``defer_copies`` (a copy stays in flight until ``finish_copies()``).
    """

    name = "loopback"
    remote_writer = False

    def __init__(
        self,
        copy_fn: Optional[CopyFn] = None,
        *,
        fail_copy_every: int = 0,
        drop_ready_every: int = 0,
        never_answer: bool = False,
        duplicate_ready: bool = False,
        defer_copies: bool = False,
    ):
        self._copy_fn = copy_fn
        self._fail_copy_every = fail_copy_every
        self._drop_ready_every = drop_ready_every
        self._never_answer = never_answer
        self._duplicate_ready = duplicate_ready
        self._defer_copies = defer_copies
        self._pending_copies: List[Tuple[int, int, int]] = []  # (ctx_rank, gen_rank, rid)
        self._ctx: Dict[int, Any] = {}
        self._gen: Dict[int, Any] = {}
        self._lock = threading.RLock()
        self._work: Deque[Tuple[str, Any]] = collections.deque()
        self._busy: List[Tuple[int, ReturnRequest]] = []
        # (ctx_rank, rid) -> {"dest", "view", "writers": {gen_rank: None|True|False}, "expected": n,
        # "aborted": bool}
        self._returns: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._waiting: Dict[Tuple[int, int], List[Tuple[int, ReturnRequest]]] = {}
        self._polled: Dict[int, List[Tuple[int, CtxStatus, Any, str]]] = collections.defaultdict(
            list
        )
        self._num_copies = 0
        self._num_ready = 0
        self.ack_while_pending = 0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self.copies: List[Tuple[int, int, int]] = []

    # ---- registration ----
    def register_ctx(self, ctx_rank: int, core: Any) -> None:
        self._ctx[ctx_rank] = core

    def register_gen(self, gen_rank: int, core: Any) -> None:
        self._gen[gen_rank] = core

    def bind(self, ctx_core: Any, gen_core: Any) -> None:
        if ctx_core is not None:
            self.register_ctx(ctx_core.instance_rank, ctx_core)
        if gen_core is not None:
            self.register_gen(gen_core.instance_rank, gen_core)

    # ---- threading ----
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="loopback-ctx", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(0.005)
            self._wake.clear()
            self.pump()

    def shutdown(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    # ---- generation side ----
    def gen_submit(self, req: ReturnRequest) -> None:
        with self._lock:
            for peer in req.ctx_peers:
                self._num_ready += 1
                if self._drop_ready_every and self._num_ready % self._drop_ready_every == 0:
                    continue
                self._work.append(("ready", (peer.instance_rank, req)))
                if self._duplicate_ready:
                    self._work.append(("ready", (peer.instance_rank, req)))
        self._wake.set()

    # ---- context side ----
    def ctx_destination_ready(self, rid: int, dest: Any, ctx_rank: Optional[int] = None) -> None:
        with self._lock:
            self._work.append(("dest", (rid, dest, ctx_rank)))
        self._wake.set()

    def ctx_reject(self, rid: int, reason: str) -> None:
        with self._lock:
            self._work.append(("reject", (rid, reason)))
        self._wake.set()

    def ctx_poll_rank(self, ctx_rank: int) -> List[Tuple[int, CtxStatus, Any, str]]:
        with self._lock:
            out, self._polled[ctx_rank] = self._polled[ctx_rank], []
        return out

    def ctx_poll(self) -> List[Tuple[int, CtxStatus, Any, str]]:
        # A loopback serving several context cores is polled per rank (``ctx_poll_rank``); the context core
        # calls this through a per-rank view (``LoopbackTransport.view(ctx_rank)``).
        raise NotImplementedError("poll a LoopbackTransport through view(ctx_rank)")

    def ctx_abort(self, rid: int) -> None:
        # A destination with a copy still running is reported FAILED once that copy finished.
        with self._lock:
            for key in [k for k in self._returns if k[1] == rid]:
                entry = self._returns[key]
                if any(v is None for v in entry["writers"].values()):
                    entry["aborted"] = True
                    continue
                self._returns.pop(key)
                self._polled[key[0]].append((rid, CtxStatus.FAILED, entry["dest"], "aborted"))
                for g in entry["writers"]:
                    self._answer(g, rid, key[0], Answer.DROPPED)
            for key in [k for k in self._waiting if k[1] == rid]:
                for gen_rank, _ in self._waiting.pop(key):
                    self._answer(gen_rank, rid, key[0], Answer.DROPPED)
                self._polled[key[0]].append((rid, CtxStatus.FAILED, None, "aborted"))

    def ctx_inflight_rank(self, ctx_rank: int, rid: int) -> bool:
        """A destination of (ctx_rank, rid) is taken, delivered or written and not yet polled."""
        with self._lock:
            if (ctx_rank, rid) in self._returns:
                return True
            if any(r == rid for r, _, _, _ in self._polled[ctx_rank]):
                return True
            return any(
                kind == "dest" and item[0] == rid and item[2] in (None, ctx_rank)
                for kind, item in self._work
            )

    def ctx_inflight(self, rid: int) -> bool:
        return any(self.ctx_inflight_rank(r, rid) for r in list(self._ctx))

    def dest_open(self, dest: Any) -> bool:
        """Tests: whether a copy into ``dest`` may still run."""
        with self._lock:
            return any(
                e["dest"] is dest and any(v is None for v in e["writers"].values())
                for e in self._returns.values()
            )

    def finish_copies(self) -> int:
        """Complete the copies ``defer_copies`` kept in flight; returns how many finished."""
        with self._lock:
            pending, self._pending_copies = self._pending_copies, []
        for ctx_rank, gen_rank, rid in pending:
            self._finish_copy(ctx_rank, gen_rank, rid)
        return len(pending)

    def view(self, ctx_rank: int) -> "_LoopbackCtxView":
        return _LoopbackCtxView(self, ctx_rank)

    # ---- the context-side worker ----
    def pump(self) -> int:
        """Process queued work until the queue is empty; returns the number of items processed."""
        n = 0
        retried = False
        while True:
            with self._lock:
                if not self._work:
                    # BUSY READYs are retried once per pump (a READY still BUSY waits for the next pump).
                    if self._busy and not retried:
                        retried = True
                        retry, self._busy = self._busy, []
                        self._work.extend(("ready", item) for item in retry)
                    if not self._work:
                        return n
                kind, item = self._work.popleft()
            n += 1
            if kind == "ready":
                self._on_ready(*item)
            elif kind == "dest":
                self._on_dest(*item)
            elif kind == "reject":
                self._on_reject(*item)

    def _answer(self, gen_rank: int, rid: int, ctx_rank: int, answer: Answer) -> None:
        with self._lock:
            if (ctx_rank, gen_rank, rid) in self._pending_copies:
                # An answer while that writer's copy still runs: what the return path engine counts as
                # ``ack_while_pending`` (an error that must stay 0).
                self.ack_while_pending += 1
        if self._never_answer:
            return
        gen = self._gen.get(gen_rank)
        if gen is not None:
            gen.gen_answer(rid, ctx_rank, answer)

    def _on_ready(self, ctx_rank: int, req: ReturnRequest) -> None:
        ctx = self._ctx.get(ctx_rank)
        if ctx is None:
            self._answer(req.gen_rank, req.rid, ctx_rank, Answer.NONE)
            return
        view = ctx.ctx_away_lookup(
            req.gen_instance,
            req.rid,
            req.gen_rank,
            req.fa_digest,
            gen_deadline_ms=req.deadline_ms,
        )
        if view is Lookup.NONE:
            self._answer(req.gen_rank, req.rid, ctx_rank, Answer.NONE)
            return
        if view is Lookup.REJECT:
            self._answer(req.gen_rank, req.rid, ctx_rank, Answer.DROPPED)
            return
        if view is Lookup.BUSY:
            with self._lock:
                self._busy.append((ctx_rank, req))
            return
        key = (ctx_rank, req.rid)
        with self._lock:
            entry = self._returns.get(key)
            if entry is not None and req.gen_rank in entry["writers"]:
                return  # a duplicate READY of a writer already served
            if entry is None and key in self._waiting:
                # A destination was requested for this key: wait for it with the other writers.
                if all(g != req.gen_rank for g, _ in self._waiting[key]):
                    self._waiting[key].append((req.gen_rank, req))
                return
            if entry is None:
                dest = ctx.ctx_take_destination(req.rid, view.ordinals, False, False)
                if dest is None:
                    self._waiting.setdefault(key, []).append((req.gen_rank, req))
                    first = len(self._waiting[key]) == 1
                    if first:
                        ctx.ctx_request_destination(req.rid, view.ordinals)
                    return
                entry = self._returns[key] = {
                    "dest": dest,
                    "view": view,
                    "writers": {},
                    "expected": max(1, view.num_writers),
                    "aborted": False,
                }
            entry["writers"][req.gen_rank] = None
        self._copy(ctx_rank, req.gen_rank, req.rid)

    def _on_dest(self, rid: int, dest: Any, ctx_rank: Optional[int] = None) -> None:
        with self._lock:
            keys = [k for k in self._waiting if k[1] == rid and ctx_rank in (None, k[0])]
            if not keys and ctx_rank is not None:
                # The waiting writers were aborted meanwhile: hand the unused destination back.
                self._polled[ctx_rank].append((rid, CtxStatus.FAILED, dest, "aborted"))
                return
        for key in keys:
            ctx_rank = key[0]
            ctx = self._ctx[ctx_rank]
            with self._lock:
                waiting = self._waiting.pop(key, None)
            if not waiting:
                continue
            view = ctx.ctx_away_lookup(
                waiting[0][1].gen_instance, rid, waiting[0][0], waiting[0][1].fa_digest
            )
            if not isinstance(view, AwayView):
                # The request is stopping or gone on this rank: no writer starts.
                for gen_rank, _ in waiting:
                    self._answer(gen_rank, rid, ctx_rank, Answer.DROPPED)
                with self._lock:
                    self._polled[ctx_rank].append((rid, CtxStatus.FAILED, dest, "refused"))
                continue
            with self._lock:
                self._returns[key] = {
                    "dest": dest,
                    "view": view,
                    "writers": {g: None for g, _ in waiting},
                    "expected": max(1, view.num_writers),
                    "aborted": False,
                }
            for gen_rank, _ in waiting:
                self._copy(ctx_rank, gen_rank, rid)

    def _on_reject(self, rid: int, reason: str) -> None:
        for key in [k for k in self._waiting if k[1] == rid]:
            for gen_rank, _ in self._waiting.pop(key):
                self._answer(gen_rank, rid, key[0], Answer.DROPPED)

    def _copy(self, ctx_rank: int, gen_rank: int, rid: int) -> None:
        if self._defer_copies:
            with self._lock:
                self._pending_copies.append((ctx_rank, gen_rank, rid))
            return
        self._finish_copy(ctx_rank, gen_rank, rid)

    def _finish_copy(self, ctx_rank: int, gen_rank: int, rid: int) -> None:
        key = (ctx_rank, rid)
        with self._lock:
            entry = self._returns.get(key)
        if entry is None:
            return
        self._num_copies += 1
        ok = not (self._fail_copy_every and self._num_copies % self._fail_copy_every == 0)
        if ok and not entry["aborted"] and self._copy_fn is not None:
            self._copy_fn(rid, ctx_rank, gen_rank, entry["view"], entry["dest"])
        self.copies.append((rid, ctx_rank, gen_rank))
        with self._lock:
            entry["writers"][gen_rank] = ok
            if any(v is None for v in entry["writers"].values()):
                return
            if not entry["aborted"] and len(entry["writers"]) < entry["expected"]:
                return
            # Every writer of this destination has reported (or the request was aborted and every started
            # copy finished): one status for the destination, then the answers.
            self._returns.pop(key, None)
            all_ok = all(entry["writers"].values()) and not entry["aborted"]
            status = CtxStatus.DONE if all_ok else CtxStatus.FAILED
            detail = "" if all_ok else ("aborted" if entry["aborted"] else "copy_failed")
            self._polled[ctx_rank].append((rid, status, entry["dest"], detail))
        for g in entry["writers"]:
            self._answer(g, rid, ctx_rank, Answer.DONE if all_ok else Answer.DROPPED)


class _LoopbackCtxView(ReturnTransport):
    """One context rank's view of a shared LoopbackTransport."""

    name = "loopback"
    remote_writer = False

    def __init__(self, base: LoopbackTransport, ctx_rank: int):
        self._base = base
        self._rank = ctx_rank

    def bind(self, ctx_core: Any, gen_core: Any) -> None:
        self._base.bind(ctx_core, gen_core)

    def gen_submit(self, req: ReturnRequest) -> None:
        self._base.gen_submit(req)

    def ctx_destination_ready(self, rid: int, dest: Any) -> None:
        self._base.ctx_destination_ready(rid, dest, ctx_rank=self._rank)

    def ctx_reject(self, rid: int, reason: str) -> None:
        self._base.ctx_reject(rid, reason)

    def ctx_poll(self) -> List[Tuple[int, CtxStatus, Any, str]]:
        return self._base.ctx_poll_rank(self._rank)

    def ctx_abort(self, rid: int) -> None:
        self._base.ctx_abort(rid)

    def ctx_inflight(self, rid: int) -> bool:
        return self._base.ctx_inflight_rank(self._rank, rid)


# ---------------------------------------------------------------------------------------------------------
# Registered transports
# ---------------------------------------------------------------------------------------------------------

TransportFactory = Callable[..., ReturnTransport]
_FACTORIES: Dict[str, TransportFactory] = {}


def register_transport(name: str, factory: TransportFactory) -> None:
    """Make return path ``name`` available to ``create_transport``."""
    _FACTORIES[name] = factory


def create_transport(name: str, **kwargs: Any) -> ReturnTransport:
    """The registered transport of return path ``name``.

    A path not registered yet is looked up as the module ``transport_<name>`` of this package, which
    registers itself on import. The factory receives the runtime's keyword arguments (``config``,
    ``kv_cache_manager``, ``transfer_worker``, ``wire``, ``instance_name``, ``instance_rank``,
    ``device_id``).

    Raises:
        ValueError: no transport of that name exists in this build.
    """
    if name not in _FACTORIES:
        module = f"{__package__}.transport_{name}" if __package__ else f"transport_{name}"
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as e:
            if e.name != module:
                raise
    factory = _FACTORIES.get(name)
    if factory is None:
        raise ValueError(
            f"return_path={name!r}: no registered return transport of that name in this build "
            f"(available: {', '.join(sorted(_FACTORIES)) or 'none'})"
        )
    return factory(**kwargs)
