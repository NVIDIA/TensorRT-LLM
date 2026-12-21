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
"""Core HTTP/SSE reverse proxy, retry loop, and /_gateway/* admin endpoints."""

import asyncio
import contextlib
import fcntl
import json
import math
import os
import time
import weakref

from .fleet import Backend, decode_json_object, extra_pool
from .handover import HANDLERS, HANDOVER_REASONS, INFLIGHT, Handover, spawn
from .health import PROBE_PATH, is_refusal, note_refusal, probe, probe_addr, save_router_state
from .mirror import mirror_request, mirror_table
from .protocol import (
    ANONYMOUS_USER,
    DEFAULT_POOL,
    ERROR_REASONS,
    HOLD_POLL_INTERVAL,
    LOG,
    RELAY_CHUNK,
    REQUEST_HEAD_TIMEOUT,
    RETRY_STATUS_PATHS,
    RETRY_STATUSES,
    SSE_ROTATED,
    STRIP_REQUEST_HEADERS,
    ClientAbandoned,
    RequestTrace,
    UpstreamAnswered,
    close,
    error_response,
    error_side,
    extract_key,
    fmt_time,
    format_host_header,
    header_value,
    hold_answer,
    in_thread,
    json_response,
    parse_request_head,
    parse_response_head,
    read_body,
    read_head,
    read_upstream,
    rewrite_sse_head,
    short_convo,
    write_client,
)
from .router import conversation_key, known_policies, registration_path, with_backend_conversation
from .sse import (
    BufferedUpstream,
    SseTracker,
    emit_sse_payload,
    relay_chunked_sse,
    relay_close_delimited_sse,
    relay_sized_sse,
)
from .supervisor import start_server, stop_server


def _is_managed_registration_file(reg):
    """True when `reg` already exists on disk as a non-manual (or unreadable) registration."""
    if not os.path.exists(reg):
        return False
    try:
        with open(reg) as handle:
            existing_record = json.load(handle)
    except (OSError, ValueError):
        return True
    return not isinstance(existing_record, dict) or not existing_record.get("manual")


@contextlib.contextmanager
def _registration_lock(reg):
    """Serialize registration mutations with `serve.sh` via `<reg>.lock`."""
    lock_path = reg + ".lock"
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


@contextlib.contextmanager
def _cross_pool_registration_lock(fleet_dir):
    """Serialize cross-pool manual registration commits across coroutines and gateway processes."""
    lock_path = os.path.join(fleet_dir, ".registration.lock")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _write_manual_registration(reg, record, cross_pool_dir=None, other_pool_regs=()):
    """Write a manual registration under cross-pool and `<reg>.lock`, enforcing uniqueness and managed ownership."""
    stack = contextlib.ExitStack()
    with stack:
        if cross_pool_dir is not None:
            stack.enter_context(_cross_pool_registration_lock(cross_pool_dir))
            for other_pool, other_reg in other_pool_regs:
                if os.path.exists(other_reg):
                    return ("other_pool", other_pool)
        stack.enter_context(_registration_lock(reg))
        if _is_managed_registration_file(reg):
            return ("managed", None)
        tmp = "%s.http.%d.%d.tmp" % (reg, os.getpid(), time.time_ns())
        try:
            with open(tmp, "w") as handle:
                json.dump(record, handle)
            os.replace(tmp, reg)
        finally:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        return ("ok", None)


_UNCHECKED_STAMP = object()


def _inspect_registration_file(reg):
    """Inspect a registration file once, distinguishing missing, unreadable, managed, and manual.

    Returns ``("missing", None)``, ``("managed", stamp)``, or ``("manual", stamp)``.
    Raises ``OSError`` for filesystem/read errors other than ``FileNotFoundError``.
    """
    try:
        with open(reg, "rb") as handle:
            st = os.fstat(handle.fileno())
            data = handle.read(65536)
    except FileNotFoundError:
        return "missing", None
    stamp = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size, data)
    try:
        record = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return "managed", stamp
    if not isinstance(record, dict) or not record.get("manual"):
        return "managed", stamp
    return "manual", stamp


def _registration_file_stamp(reg):
    """Return a version stamp for a registration file, or None if absent.

    Raises ``OSError`` for unreadable files other than ``FileNotFoundError``.
    """
    _, stamp = _inspect_registration_file(reg)
    return stamp


def _remove_manual_registration(reg, cross_pool_dir=None, expected_stamp=_UNCHECKED_STAMP):
    """Remove a manual registration under cross-pool and `<reg>.lock`.

    Returns ``"removed"``, ``"managed"``, ``"replaced"``, or ``"missing"``.
    ``expected_stamp=None`` asserts the file was absent at request start (so a
    concurrently created file is treated as ``"replaced"`` rather than deleted).
    Raises ``OSError`` on non-ENOENT read or unlink errors.
    """
    with contextlib.ExitStack() as stack:
        if cross_pool_dir is not None:
            stack.enter_context(_cross_pool_registration_lock(cross_pool_dir))
        stack.enter_context(_registration_lock(reg))
        kind, current_stamp = _inspect_registration_file(reg)
        if kind == "managed":
            return "managed"
        if expected_stamp is not _UNCHECKED_STAMP:
            if current_stamp != expected_stamp:
                if expected_stamp is not None and current_stamp is None:
                    return "missing"
                return "replaced"
        if kind != "missing":
            os.remove(reg)
        return "removed"


def _fleet_reg_lock(fleet):
    """Per-event-loop lock serializing registration commits across pools."""
    loop = asyncio.get_running_loop()
    locks = getattr(fleet, "_reg_locks", None)
    if locks is None:
        locks = weakref.WeakKeyDictionary()
        fleet._reg_locks = locks
    lock = locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        locks[loop] = lock
    return lock


def _find_other_pool_registration(fleet, job_id, exclude_pool):
    """Return the pool name where job_id already exists (in memory or on disk), or None."""
    other = fleet.backends.get(job_id)
    if other is not None and other.pool != exclude_pool:
        return other.pool
    for name in fleet.pool_names():
        if name == exclude_pool:
            continue
        other_reg = registration_path(fleet.pool_dir(name), job_id)
        if other_reg is not None and os.path.exists(other_reg):
            return name
    return None


class Gateway:
    """Terminates client connections and forwards them to the active backend."""

    def __init__(self, fleet):
        self.fleet = fleet
        self.handover = Handover(fleet)

    async def handle(self, reader, writer):
        # A thin wrapper purely so the accounting cannot be escaped: `_handle`
        # returns from eight different places, and wrapping the body instead
        # would mean trusting every future early return to remember. Anything
        # that reaches the connection handler at all is in flight, including
        # the requests that never get as far as a backend.
        #
        # The task is held for the same span. Once the client's socket has
        # reached EOF, nothing the event loop holds leads back to this task:
        # the loop references tasks only weakly, asyncio stops polling a socket
        # at EOF, and a backend connection's protocol references its reader
        # only weakly. A handler still waiting on its backend then gets
        # garbage-collected mid-await ("Task was destroyed but it is
        # pending!"). The pumped-body path hits exactly that, and it is the
        # path that has to wait for the backend after the client's EOF: it
        # serves clients that half-close after their upload.
        task = asyncio.current_task()
        HANDLERS.add(task)
        try:
            with INFLIGHT:
                await self._handle(reader, writer)
        finally:
            HANDLERS.discard(task)

    async def _handle(self, reader, writer):
        peer = writer.get_extra_info("peername")
        started = time.time()
        trace = RequestTrace()
        try:
            head_timeout = getattr(self.fleet.args, "client_head_timeout", REQUEST_HEAD_TIMEOUT)
            head, rest = await read_head(reader, timeout=head_timeout)
            if head is None:
                await close(writer)
                return
            method, path, headers = parse_request_head(head)
        # OSError, not just ConnectionError: reader.read raises other OSError
        # subclasses (a socket timeout, for one). ConnectionError is itself an
        # OSError subclass, so this only widens. Letting one escape means the
        # task dies with an unretrieved exception and close(writer) never runs,
        # leaking the connection.
        except (ValueError, OSError, asyncio.TimeoutError) as exc:
            # INFO, not DEBUG: the gateway runs at INFO, so an unparsable
            # client request used to leave no trace whatsoever -- and that is
            # the single failure mode a client-integration bug presents as.
            LOG.info("dropped rid=%s from %s: %s", trace.rid, peer, exc)
            await close(writer)
            return

        if path.startswith("/_gateway/"):
            # `rest` has to travel with the request: read_head returns whatever
            # arrived past the head, and for a small control POST that is the
            # entire body. Dropping it leaves the control handler waiting for
            # bytes that were already consumed, which the client sees as a hang.
            await self.serve_introspection(method, path, headers, rest, reader, writer)
            return

        key = extract_key(headers) or ANONYMOUS_USER
        if key not in self.fleet.users:
            LOG.info("401 %s %s user=%r [rid=%s]", method, path, key, trace.rid)
            await respond(writer, error_response(401))
            return

        try:
            body, rest = await read_body(reader, rest, headers, self.fleet.args.max_body_buffer)
        except (ValueError, OSError) as exc:
            LOG.info("dropped rid=%s from %s reading body: %s", trace.rid, peer, exc)
            await close(writer)
            return

        convo = (
            conversation_key(headers, body, self.fleet.router.key_sources)
            if self.fleet.args.route_by_conversation
            else None
        )
        trace.conversation = convo
        # Resolved once. Discovery and election run on their own timers and may
        # move things while this request is in flight; everything below must
        # keep talking about the same backend, or the inflight count is
        # incremented on one and decremented on another.
        job_id = self.route(convo)
        backend = self.fleet.backends.get(job_id) if job_id else None
        held = 0.0
        if backend is None:
            job_id, backend, held = await self.hold_for_backend(convo)
        if backend is None:
            LOG.info(
                "503 %s %s user=%s (no backend%s) [rid=%s]",
                method,
                path,
                key,
                ", held %.0fs" % held if held else "",
                trace.rid,
            )
            await respond(writer, error_response(503, retry_after=20))
            return
        if held:
            LOG.info(
                "held %s %s user=%s %.0fs for a backend; now %s [rid=%s]",
                method,
                path,
                key,
                held,
                job_id,
                trace.rid,
            )
        trace.pool = extra_pool(backend)
        status = "-"
        tried = []
        # Whether a server error may go to another backend rather than to the
        # client (UpstreamAnswered): only a buffered body can be sent twice,
        # and only inference is safe to send twice.
        window = self.fleet.args.retry_server_errors_within
        answers_retryable = (
            window > 0 and body is not None and path.split("?", 1)[0] in RETRY_STATUS_PATHS
        )
        # Closing the client socket sits in its own finally so that no amount of
        # bookkeeping trouble above can leak the connection.
        try:
            while True:
                # The attempt's own backend, because job_id moves when a retry
                # picks another one and the decrement below must land on the
                # counter the increment did. Getting this wrong leaks inflight
                # on one backend and underflows another, and the router places
                # on those numbers.
                here, here_backend = job_id, backend
                retry_by = 0.0
                if answers_retryable and len(tried) < self.fleet.args.retry_upstream:
                    retry_by = time.time() + window
                self.fleet.inflight[here] += 1
                attempt_epoch = getattr(here_backend, "health_epoch", 0)
                try:
                    status = await self.proxy(
                        here_backend,
                        method,
                        path,
                        headers,
                        rest,
                        body,
                        reader,
                        writer,
                        key,
                        trace,
                        retry_by,
                    )
                    break
                # ValueError covers an unusable upstream head: read_head raises
                # it past MAX_HEAD_BYTES and parse_response_head on a malformed
                # one. Both happen before anything is written downstream, so
                # 502 is safe here -- without it the client just sees the
                # socket close with no status at all. Framing failures after
                # the head is out are caught in relay_response, which cannot
                # use this path.
                except ClientAbandoned:
                    # The client gave up waiting -- on this fleet that is the
                    # Codex 120s no-response timeout -- and its retry is
                    # already on its way with the same conversation key. Two
                    # consequences, both handled here and nowhere else:
                    #
                    # The upstream socket is already closed (proxy's finally),
                    # which arms the serving stack's own abort chain: the
                    # disagg proxy cancels its worker requests, and the
                    # worker's 1Hz disconnect poll aborts the engine request,
                    # queued or running. The abandoned request stops holding a
                    # queue slot for a response nobody can receive.
                    #
                    # The pin is dropped -- but only when nothing was
                    # delivered. Zero events is the timeout signature: the
                    # request never got its first byte, which is a statement
                    # about the backend's queue, so the retry must be free to
                    # land elsewhere. A stream that died with events already
                    # delivered is a different animal (mid-stream disconnect),
                    # and re-homing those would shed load the backend was in
                    # fact serving.
                    delivered = trace.tracker.events if trace.tracker else 0
                    if convo is not None and delivered == 0:
                        was = self.fleet.router.unpin(convo)
                        LOG.warning(
                            "client abandoned before first event; unpinned %s (was %s) [%s]",
                            short_convo(convo),
                            was,
                            trace.detail(),
                        )
                    else:
                        LOG.warning(
                            "client abandoned after %d event(s); pin kept [%s]",
                            delivered,
                            trace.detail(),
                        )
                    # 499, nginx's "client closed request". No response is
                    # written: there is no one to write it to.
                    status = "499"
                    break
                except UpstreamAnswered as exc:
                    # Ahead of the generic handler, which would also retry it
                    # but answer a 502 of its own when it cannot; this one has
                    # the backend's answer to give instead. Not a refusal
                    # either: a single backend error says nothing about
                    # whether the backend is still there, and the retry costs
                    # one more request where a drop would cost every pin on it.
                    LOG.warning(
                        "upstream %s answered %s before the client saw any of it [%s]",
                        here_backend.url,
                        exc.status,
                        trace.detail(),
                    )
                    nxt = None
                    if len(tried) < self.fleet.args.retry_upstream:
                        tried.append(here)
                        nxt = self.route(convo, exclude=tried)
                    nxt_backend = self.fleet.backends.get(nxt) if nxt else None
                    if nxt_backend is None:
                        status = await self.deliver_held(writer, exc, trace)
                        break
                    job_id, backend = nxt, nxt_backend
                    LOG.info(
                        "retrying on %s after %s answered %s [%s]",
                        job_id,
                        here,
                        exc.status,
                        trace.detail(),
                    )
                    trace.pool = extra_pool(backend)
                except (ConnectionError, OSError, ValueError) as exc:
                    # `side` distinguishes a backend that never answered from
                    # one whose response could not be handed to the client.
                    # Both used to be logged as "upstream failed" and counted
                    # as 502, which blamed the serving job for client-side
                    # disconnects. "upstream" is the justified default HERE and
                    # only here: every untagged failure that can reach this
                    # handler is backend-side (open_connection, the request
                    # head write, or read_head on the upstream reader). All
                    # client writes happen inside relay_response, which handles
                    # them itself.
                    side = error_side(exc, "upstream")
                    LOG.warning(
                        "upstream %s failed side=%s: %s [%s]",
                        here_backend.url,
                        side,
                        exc,
                        trace.detail(),
                    )
                    if (
                        side == "upstream"
                        and is_refusal(exc)
                        and self.fleet.backends.get(here) is here_backend
                        and getattr(here_backend, "health_epoch", 0) == attempt_epoch
                    ):
                        note_refusal(
                            here_backend,
                            time.time(),
                            self.fleet.args.refusal_window,
                            self.fleet.args.refusals_before_drop,
                        )
                    # Retry only when nothing reached the client and the
                    # request body can still be replayed intact. A client-side
                    # failure has already had bytes written to it, so re-sending
                    # would put a second response into the same stream; an
                    # unbuffered upload whose body bytes were already sent or
                    # read from the client socket cannot be replayed without
                    # truncating the retry.
                    nxt = None
                    if (
                        side == "upstream"
                        and not trace.request_body_consumed
                        and trace.request_body_error is None
                        and len(tried) < self.fleet.args.retry_upstream
                    ):
                        tried.append(here)
                        nxt = self.route(convo, exclude=tried)
                    if nxt is None:
                        status = "502"
                        await respond(writer, error_response(502))
                        break
                    job_id, backend = nxt, self.fleet.backends.get(nxt)
                    if backend is None:
                        # Retired between the route call and here. Nothing was
                        # written downstream, so this is still a clean 502.
                        status = "502"
                        await respond(writer, error_response(502))
                        break
                    LOG.info("retrying on %s after %s failed [%s]", job_id, here, trace.detail())
                    trace.pool = extra_pool(backend)
                    trace.attempt += 1
                finally:
                    self.fleet.inflight[here] -= 1
        finally:
            LOG.info(
                "%s %s %s user=%s backend=%s convo=%s %.1fs%s [%s]",
                status,
                method,
                path,
                key,
                job_id,
                short_convo(convo),
                time.time() - started,
                " retried=%d" % len(tried) if tried else "",
                trace.detail(),
            )
            await close(writer)

    async def serve_introspection(self, method, path, headers, rest, reader, writer):
        if path == "/_gateway/health":
            # Deliberately unauthenticated: whatever watches the gateway from
            # outside has no reason to hold an allowlist entry, and the answer
            # names no user and no request.
            # Over every pool: routing is one pool, so the gateway can serve
            # while any of them has a healthy backend. Without extra pools this
            # is `active`, exactly as it always was.
            active = self.fleet.overall_active()
            payload = {
                "status": "ok" if active is not None else "no_backend",
                # Which deployment is answering, so a caller about to stop a
                # serving job can check it has reached the right gateway.
                "deployment": os.path.basename(os.path.normpath(self.fleet.args.fleet_dir)),
                "active": active,
                "pending": self.fleet.pending[0] if self.fleet.pending else None,
                "uptime_s": round(time.time() - self.fleet.started),
            }
            if self.fleet.pools:
                # Whether each pool's fleet has anything healthy right now.
                payload["pools"] = {
                    name: {"status": "ok" if job else "no_backend", "active": job}
                    for name, job in self.fleet.pool_actives()
                }
            await respond(writer, json_response(payload))
            return
        if path in ("/_gateway/start_server", "/_gateway/stop_server"):
            if extract_key(headers) not in self.fleet.users:
                await respond(writer, error_response(401))
                return
            if method != "POST":
                await respond(writer, error_response(405))
                return
            # These two submit and cancel serving jobs, which makes them
            # lifecycle actions arriving by a route that never consulted the
            # supervisor lock. Harmless while one gateway is running and not
            # harmless at all while two are: see lifecycle_refusal().
            refusal = self.handover.lifecycle_refusal()
            if refusal is not None:
                LOG.warning("refusing %s: %s", path, refusal["error"])
                await respond(writer, json_response(refusal, 409, "Conflict"))
                return
            # The default pool's jobs only: these predate pools, and a
            # `stop_server` releasing jobs another pool's fleet config owns
            # would be a surprise nobody could undo quickly.
            if path.endswith("/start_server"):
                status, payload = await start_server(self.fleet.lifecycle_view())
            else:
                status, payload = await stop_server(self.fleet.lifecycle_view())
            await respond(writer, json_response(payload, status, ERROR_REASONS.get(status, "OK")))
            return
        if path == "/_gateway/ready":
            # Unauthenticated for the same reason /_gateway/health is: the
            # answer names no user and no request. It is also what an outgoing
            # gateway polls on a successor that has not necessarily read the
            # users file yet, and gating it would make an empty allowlist -- a
            # routine state on a fresh deployment -- indistinguishable from a
            # successor that never came up.
            ready, why = self.handover.ready()
            status = 200 if ready else 503
            payload = {"ready": ready, "pid": os.getpid(), "detail": why}
            if self.fleet.pools:
                # What a predecessor checks before handing this process its
                # listener: a pool it serves and this one does not would drop
                # out of routing and supervision. See _wait_ready().
                payload["pools"] = list(self.fleet.pools)
            # The pid is load-bearing, not diagnostic: during a handover two
            # processes share this port, so the poller needs to know which one
            # answered. See successor_ready().
            await respond(writer, json_response(payload, status, ERROR_REASONS.get(status, "OK")))
            return
        if path == "/_gateway/handover":
            # Authenticated like the routing endpoints below, and for a
            # stronger version of the same reason: this one replaces the
            # process every other user's traffic is going through.
            if extract_key(headers) not in self.fleet.users:
                await respond(writer, error_response(401))
                return
            if method == "GET":
                await respond(writer, json_response(self.handover.status()))
                return
            if method != "POST":
                await respond(writer, error_response(405))
                return
            drop = []
            if self.fleet.pools:
                # Only a gateway with extra pools has any to drop, so only it
                # reads the body; without them the POST is handled exactly as
                # it always was. Read leniently: anything that is not a JSON
                # object asks for nothing, and only `drop_pools`, when
                # present, has to be well formed.
                try:
                    body, _ = await read_body(reader, rest, headers, 64 * 1024)
                except (ValueError, OSError):
                    body = None
                drop = (decode_json_object(body) or {}).get("drop_pools", [])
                if not isinstance(drop, list) or not all(isinstance(name, str) for name in drop):
                    await respond(
                        writer,
                        json_response(
                            {
                                "status": "bad_request",
                                "detail": "drop_pools must be a list of pool names",
                            },
                            400,
                            HANDOVER_REASONS[400],
                        ),
                    )
                    return
            status, payload = await self.handover.start(drop_pools=drop)
            reason = HANDOVER_REASONS.get(status, "OK")
            await respond(writer, json_response(payload, status, reason))
            return
        if path in (
            "/_gateway/route",
            "/_gateway/mirror",
            "/_gateway/pin",
            "/_gateway/drain",
            "/_gateway/backend",
            "/_gateway/backend/remove",
        ):
            # Authenticated: these change how every other user's traffic is
            # placed, which is not something an unlisted caller should reach.
            if extract_key(headers) not in self.fleet.users:
                await respond(writer, error_response(401))
                return
            if method != "POST":
                await respond(writer, error_response(405))
                return
            status, payload = await self.control(path, rest, reader, headers)
            await respond(writer, json_response(payload, status, ERROR_REASONS.get(status, "OK")))
            return
        if path == "/_gateway/fleet":
            if extract_key(headers) not in self.fleet.users:
                await respond(writer, error_response(401))
                return
            now = time.time()
            router = self.fleet.router
            accepting = self.fleet.accepting()
            expiring = self.fleet.expiring(now)
            conversations = router.counts(self.fleet.backends)
            mirrors = mirror_table(self.fleet.mirrors)
            backends = {}
            for job_id, b in sorted(self.fleet.backends.items()):
                state = self.fleet.state_for(b.pool)
                entry = {
                    "url": b.url,
                    "healthy": b.healthy,
                    "healthy_for_s": round(now - b.healthy_since) if b.healthy_since else None,
                    "probe_timeouts": b.timeouts,
                    "state": b.state,
                    "ends_at": fmt_time(b.end_time),
                    "ends_in_s": round(b.end_time - now),
                    "last_beat_s": round(now - b.heartbeat, 1),
                    "inflight": self.fleet.inflight.get(job_id, 0),
                    "conversations": conversations.get(job_id, 0),
                    "accepting": job_id in accepting,
                    "superseded": job_id in state.superseded,
                    "revived": self.fleet.revived.get(job_id, (0, 0.0))[0],
                    "draining": job_id in state.draining,
                    # Pinned conversations are moving off it (Fleet.expiring).
                    "expiring": job_id in expiring,
                }
                if self.fleet.pools:
                    # Which fleet directory it registered in -- and so which
                    # fleet config supervises it. Routing does not read it.
                    entry["pool"] = b.pool
                backends[job_id] = entry
            payload = {
                # The same answer /_gateway/health gives; each pool's own
                # election is under "pools".
                "active": self.fleet.overall_active(),
                "pending_successor": self.fleet.pending[0] if self.fleet.pending else None,
                # Which backends are being copied elsewhere, and how those
                # copies have fared. Here rather than in /_gateway/health
                # because a mirror is an operator's business, not a caller's.
                # mirroring values are lists of "host:port" -- one entry per
                # target -- and mirror_targets splits the counters the same
                # way, because totals across two targets answer neither
                # question anyone asks of them.
                "mirroring": mirrors,
                "mirror_stats": dict(self.fleet.mirror_stats),
                "mirror_targets": {t: dict(c) for t, c in self.fleet.mirror_target_stats.items()},
                "backends": backends,
                "routing": {
                    "enabled": self.fleet.args.route_by_conversation,
                    "policy": router.policy,
                    "key_sources": router.key_sources,
                    "manual_pins": router.manual,
                    "paused": sorted(router.paused),
                    "state_file": router.state_path,
                    "pinned": len(router.pins),
                    "hits": router.hits,
                    "misses": router.misses,
                    "rehomed": router.rehomed,
                    "relocated": router.relocated,
                    "paced": router.paced,
                    "move_rate": router.move_rate,
                    "hold_no_backend": getattr(self.fleet.args, "hold_no_backend", 0.0),
                    "accepting": sorted(accepting),
                    "serving": sorted(self.fleet.serving()),
                    "expiring": sorted(expiring),
                    "retiring": sorted(self.fleet.retiring()),
                },
            }
            if self.fleet.pools:
                payload["pools"] = self.fleet.pool_report(accepting, conversations)
                payload["routing"].update(
                    pool_affinity=router.pool_affinity,
                    conversation_pools=len(router.families),
                    held_for_pool=router.family_waits,
                    last_resort_placements=router.last_resorts,
                )
            await respond(writer, json_response(payload))
            return
        await respond(writer, error_response(404))

    async def deliver_held(self, writer, exc, trace):
        """Give the client a held server error, when nothing else can answer.

        The backend's own answer when it arrived whole, so the client sees its
        status and its message; a 502 when the backend cut that off too. Returns
        the status for the access log, with "?" when the client was gone.
        """
        if exc.answer is None:
            await respond(writer, error_response(502))
            return "502"
        try:
            await write_client(writer, exc.answer)
        except OSError as werr:
            LOG.warning(
                "could not deliver the held %s side=%s: %s [%s]",
                exc.status,
                error_side(werr),
                werr,
                trace.detail(),
            )
            return exc.status + "?"
        return exc.status

    async def hold_for_backend(self, convo):
        """Wait up to --hold-no-backend seconds for a backend this request can use.

        Returns (job_id, backend, seconds held); backend is None if none turned
        up in time. Answering 503 the moment no backend is serving is what made
        every relay gap expensive: An upstream client proxy counts 502/503/504
        from an endpoint and, after a few, pauses forwarding to all of it,
        answering every agent request with its own 503. Codex does not survive
        that, so a 2-4 min gap in production (10-20 09:42Z) cost the round in progress
        of ~100 campaigns. Holding a request instead turns a short gap into
        latency.

        The hold must stay under the client's own no-response timeout (Codex:
        120 s), since nothing is written while it lasts. The router is asked
        again only once some backend is serving: asking it with none would
        count a miss per poll and change nothing.
        """
        limit = getattr(self.fleet.args, "hold_no_backend", 0.0) or 0.0
        start = time.monotonic()
        while limit > 0 and time.monotonic() - start < limit:
            await asyncio.sleep(HOLD_POLL_INTERVAL)
            if not self.fleet.serving():
                continue
            job_id = self.route(convo)
            backend = self.fleet.backends.get(job_id) if job_id else None
            if backend is not None:
                return job_id, backend, time.monotonic() - start
        return None, None, (time.monotonic() - start) if limit > 0 else 0.0

    def route(self, convo, exclude=()):
        """Choose the backend for this request.

        `exclude` names backends this request has already failed against. They
        are removed from `serving` as well as from the candidates, because a
        pinned conversation is only re-homed when its pin is absent from
        `serving` -- leaving it there would hand the retry straight back to the
        backend that just refused it, which is precisely the loop the retry
        exists to break.
        """
        accepting = self.fleet.accepting()
        serving = self.fleet.serving()
        if exclude:
            accepting = {j: v for j, v in accepting.items() if j not in exclude}
            serving = serving - set(exclude)
        conversations = self.fleet.router.counts(accepting)
        loads = {
            job_id: (conversations.get(job_id, 0), inflight, remaining)
            for job_id, (_, inflight, remaining) in accepting.items()
        }
        # Pools are only told to the router when there is more than one: a
        # single-pool gateway places and records exactly as it always has.
        pool_of = None
        last_resort = None
        if self.fleet.pools:
            pool_of = {job_id: backend.pool for job_id, backend in self.fleet.backends.items()}
            last_resort = {j: v for j, v in self.fleet.last_resort().items() if j not in exclude}
        return self.fleet.router.route(
            convo,
            loads,
            serving,
            pool_of=pool_of,
            last_resort=last_resort,
            expiring=self.fleet.expiring(),
            retiring=self.fleet.retiring(),
        )

    async def control(self, path, rest, reader, headers):
        """Change routing while the gateway keeps running.

        Restarting to change a policy would drop the pin table, so every
        conversation in flight would rebuild the prefix cache it already had.
        Making these changes hot is what keeps "adjust the policy" from meaning
        "throw away everyone's warm cache".
        """
        try:
            body, _ = await read_body(reader, rest, headers, 64 * 1024)
        except (ValueError, OSError) as exc:
            # Answered rather than raised: an exception from here would end
            # the connection handler with nothing logged but a traceback.
            return 400, {"error": "could not read the body: %s" % exc}
        try:
            request = json.loads(body) if body else {}
        except ValueError:
            return 400, {"error": "body is not JSON"}
        if not isinstance(request, dict):
            return 400, {"error": "body must be a JSON object"}
        router = self.fleet.router

        if path.endswith("/mirror"):
            job_id = request.get("job_id")
            if not isinstance(job_id, str) or not job_id:
                return 400, {"error": "job_id is required"}
            if "target" not in request:
                return 400, {"error": "target is required (an addr:port, or null to stop)"}
            target = request["target"]
            if target in (None, "", False):
                # No target names them all. That was the whole meaning of stop
                # when a backend had one mirror, and every existing caller --
                # curl by hand, the dashboard -- says it this way.
                gone = self.fleet.mirrors.pop(job_id, None)
                router.dirty = True
                await save_router_state(self.fleet)
                LOG.info("mirror of %s stopped (was %s)", job_id, gone)
                return 200, {
                    "job_id": job_id,
                    "mirroring": [],
                    "was": ["%s:%d" % t for t in gone] if gone else None,
                    "mirrors": mirror_table(self.fleet.mirrors),
                }
            if not isinstance(target, str):
                return 400, {"error": "target must be a string addr:port"}
            host, _, port = target.rpartition(":")
            if not host or not port.isdigit() or not 0 < int(port) < 65536:
                return 400, {"error": "target must look like host:port", "target": target}
            if request.get("stop"):
                # Stop one of several. `stop` rides beside the target rather
                # than replacing the null convention above, so a caller who has
                # never heard of multiple targets loses nothing.
                targets = self.fleet.mirrors.get(job_id) or []
                pair = (host, int(port))
                if pair not in targets:
                    return 404, {
                        "error": "that target is not mirroring this backend",
                        "job_id": job_id,
                        "target": target,
                        "mirroring": ["%s:%d" % t for t in targets],
                    }
                targets.remove(pair)
                if not targets:
                    self.fleet.mirrors.pop(job_id, None)
                router.dirty = True
                await save_router_state(self.fleet)
                LOG.info(
                    "mirror of %s to %s stopped; %d target(s) remain", job_id, target, len(targets)
                )
                return 200, {
                    "job_id": job_id,
                    "mirroring": ["%s:%d" % t for t in targets],
                    "was": target,
                    "mirrors": mirror_table(self.fleet.mirrors),
                }
            # Both ends are checked before the table is written, because every
            # way this can be wrong is otherwise silent. A mirror of a backend
            # that is not served copies nothing; a mirror to an address that
            # answers nothing burns one real request per copy until the
            # auto-disable budget runs out. That budget is a backstop for a
            # target that dies later, not a way to discover a typo -- it cost
            # 50 requests to find out that a target 404ed everything, which is
            # 50 more than asking once.
            #
            # `force` exists because "not up yet" is a legitimate order to give:
            # staging the mirror before starting the target is reasonable, and
            # refusing it outright would trade one silent failure for a
            # different one. It is opt-in so that the quiet default is the safe
            # one.
            source = self.fleet.backends.get(job_id)
            if source is None:
                return 404, {
                    "error": "no such backend",
                    "backend": job_id,
                    "known": sorted(self.fleet.backends),
                }
            forced = bool(request.get("force"))
            if not source.healthy and not forced:
                return 409, {
                    "error": "backend is not serving; it would mirror nothing",
                    "backend": job_id,
                    "state": source.state,
                    "hint": 'pass "force": true to mirror it anyway',
                }
            reached = await probe_addr(host, int(port), self.fleet.args.probe_timeout)
            if reached != "ok" and not forced:
                return 502, {
                    "error": "target did not answer %s" % PROBE_PATH,
                    "target": target,
                    "probe": reached,
                    "means": {
                        "dead": "nothing is listening there, or it answered "
                        "something other than 200",
                        "timeout": "it accepted the connection but did not "
                        "answer in %.1fs" % self.fleet.args.probe_timeout,
                    }.get(reached, reached),
                    "hint": 'pass "force": true if the target is not up yet',
                }
            # Added beside whatever is already there, never in place of it.
            # Overwriting was the single-target behaviour, and keeping it
            # would make "add the second target" silently end the first
            # experiment -- the same POST that used to mean "start" has to
            # keep meaning "start", not "replace".
            targets = self.fleet.mirrors.setdefault(job_id, [])
            pair = (host, int(port))
            already = pair in targets
            if not already:
                targets.append(pair)
            # Persisted immediately rather than at the next periodic save: the
            # window between the two is exactly when a handover would hand the
            # successor a table without this in it.
            router.dirty = True
            await save_router_state(self.fleet)
            LOG.info(
                "mirroring %s to %s:%s (%d target(s) total, source healthy=%s, "
                "target probe=%s%s); responses are read and discarded",
                job_id,
                host,
                port,
                len(targets),
                source.healthy,
                reached,
                ", forced" if forced else "",
            )
            return 200, {
                "job_id": job_id,
                "mirroring": ["%s:%d" % t for t in targets],
                # Both checks are reported rather than merely implied by the
                # 200, so that a caller who passed force can see what it
                # overrode instead of having to infer it.
                "source": {"healthy": source.healthy, "state": source.state},
                "target": {"probe": reached},
                "forced": forced,
                "already": already,
                "mirrors": mirror_table(self.fleet.mirrors),
                "stats": dict(self.fleet.mirror_stats),
            }

        if path.endswith("/route"):
            changed = {}
            if "policy" in request:
                policy = request["policy"]
                custom = getattr(router, "policies", None)
                if custom is not None:
                    custom.reload()
                if policy not in known_policies(router):
                    return 400, {
                        "error": "unknown policy %r" % policy,
                        "known": list(known_policies(router)),
                    }
                router.policy = policy
                changed["policy"] = policy
            if "enabled" in request:
                self.fleet.args.route_by_conversation = bool(request["enabled"])
                changed["enabled"] = self.fleet.args.route_by_conversation
            if "sticky_ttl" in request:
                raw_ttl = request["sticky_ttl"]
                if isinstance(raw_ttl, bool):
                    return 400, {"error": "sticky_ttl must be a finite number >= 0"}
                try:
                    ttl = float(raw_ttl)
                except (TypeError, ValueError, OverflowError):
                    return 400, {"error": "sticky_ttl must be a finite number >= 0"}
                if not math.isfinite(ttl) or ttl < 0:
                    return 400, {"error": "sticky_ttl must be a finite number >= 0"}
                router.ttl = ttl
                changed["sticky_ttl"] = router.ttl
            if "key_sources" in request:
                sources = request["key_sources"]
                if not isinstance(sources, list) or not sources:
                    return 400, {"error": "key_sources must be a non-empty list"}
                bad = [
                    x
                    for x in sources
                    if not isinstance(x, str)
                    or not (x.startswith(("header:", "body:")) or x == "prefix")
                ]
                if bad:
                    return 400, {
                        "error": "unusable key sources",
                        "sources": bad,
                        "expected": "header:<name>, body:<a.b.c>, or prefix",
                    }
                router.key_sources = sources
                changed["key_sources"] = sources
            if "move_rate" in request:
                # Not kept in --router-state: a successor starts from its own
                # --handover-move-rate.
                raw_rate = request["move_rate"]
                if isinstance(raw_rate, bool):
                    return 400, {"error": "move_rate must be a finite number >= 0"}
                try:
                    rate = float(raw_rate)
                except (TypeError, ValueError, OverflowError):
                    return 400, {"error": "move_rate must be a finite number >= 0"}
                if not math.isfinite(rate) or rate < 0:
                    return 400, {
                        "error": "move_rate must be a finite number >= 0 (conversations per minute)"
                    }
                router.move_rate = rate
                changed["move_rate"] = rate
            if "lead_time" in request:
                # --lead-time, live. A longer lead brings the successor up
                # earlier, which is what gives a paced handover room to move
                # every conversation before --request-margin. Not kept in
                # --router-state either; pool views copy args on every use, so
                # the next supervision pass already relays with it.
                try:
                    lead = int(request["lead_time"])
                except (TypeError, ValueError):
                    return 400, {"error": "lead_time must be a whole number of seconds"}
                if lead < 600:
                    return 400, {
                        "error": "lead_time must be at least 600 s; a cold start is longer"
                    }
                self.fleet.args.lead_time = lead
                changed["lead_time"] = lead
            if "hold_no_backend" in request:
                # --hold-no-backend, live. Capped below Codex's 120 s
                # no-response timeout: a longer hold only turns a 503 into a
                # client timeout, which the client treats no better.
                try:
                    hold = float(request["hold_no_backend"])
                except (TypeError, ValueError):
                    return 400, {"error": "hold_no_backend must be a number of seconds"}
                if not 0 <= hold <= 110:
                    return 400, {"error": "hold_no_backend must be within 0-110 s"}
                self.fleet.args.hold_no_backend = hold
                changed["hold_no_backend"] = hold
            if "reclaim_after" in request:
                # --reclaim-after, live; pool views copy args on every use.
                raw_after = request["reclaim_after"]
                if isinstance(raw_after, bool):
                    return 400, {"error": "reclaim_after must be a finite number >= 0"}
                try:
                    after = float(raw_after)
                except (TypeError, ValueError, OverflowError):
                    return 400, {"error": "reclaim_after must be a finite number >= 0"}
                if not math.isfinite(after) or after < 0:
                    return 400, {"error": "reclaim_after must be a finite number >= 0"}
                self.fleet.args.reclaim_after = after
                changed["reclaim_after"] = after
            if not changed:
                return 400, {
                    "error": "nothing to change",
                    "accepts": [
                        "policy",
                        "enabled",
                        "sticky_ttl",
                        "key_sources",
                        "move_rate",
                        "lead_time",
                        "hold_no_backend",
                        "reclaim_after",
                    ],
                }
            router.dirty = True
            await save_router_state(self.fleet)
            LOG.info("routing changed: %s", changed)
            return 200, {
                "changed": changed,
                "policy": router.policy,
                "enabled": self.fleet.args.route_by_conversation,
            }

        if path.endswith("/pin"):
            key = request.get("conversation")
            if not isinstance(key, str) or not key:
                return 400, {"error": "conversation is required"}
            job_id = request.get("backend")
            if job_id in (None, "", False):
                removed = router.unpin(key)
                await save_router_state(self.fleet)
                LOG.info("unpinned %s (was %s)", key[:40], removed)
                return 200, {"conversation": key, "unpinned": removed}
            job_id = str(job_id)
            if job_id not in self.fleet.backends:
                return 404, {
                    "error": "no such backend",
                    "backend": job_id,
                    "known": sorted(self.fleet.backends),
                }
            router.pin(key, job_id)
            await save_router_state(self.fleet)
            LOG.info("pinned %s -> %s", key[:40], job_id)
            return 200, {"conversation": key, "backend": job_id}

        if path.endswith("/backend"):
            # Registration is a file in the fleet directory, so this endpoint
            # writes one rather than keeping a second, HTTP-shaped list of
            # backends beside it. Two sources of truth for "what is in the
            # fleet" would disagree within one discovery sweep, and the sweep
            # would win: anything registered only in memory is removed five
            # seconds later for not being in the directory.
            job_id = request.get("job_id")
            url = request.get("url")
            # Which pool's directory the record is written into, and therefore
            # which fleet config supervises the backend. Routing does not care.
            # Absent is the default pool.
            pool = request.get("pool") or DEFAULT_POOL
            if not isinstance(pool, str) or not self.fleet.known_pool(pool):
                return 400, {
                    "error": "no such pool",
                    "pool": pool,
                    "known": self.fleet.pool_names(),
                }
            reg = registration_path(self.fleet.pool_dir(pool), job_id)
            if reg is None:
                return 400, {
                    "error": "job_id must be 1-64 chars of [A-Za-z0-9._-] and start alphanumeric",
                    "job_id": job_id,
                }
            if not isinstance(url, str) or not url.startswith(("http://", "https://")):
                return 400, {"error": "url is required and must be http(s)://", "url": url}
            other_pool = _find_other_pool_registration(self.fleet, job_id, pool)
            if other_pool is not None:
                return 409, {
                    "error": "job %s is already registered in pool %s" % (job_id, other_pool),
                    "job_id": job_id,
                }
            other = self.fleet.backends.get(job_id)
            if (other is not None and not other.manual) or _is_managed_registration_file(reg):
                return 409, {
                    "error": "job %s is managed by the fleet directory and cannot be overwritten over HTTP"
                    % job_id,
                    "job_id": job_id,
                }
            record = {
                "job_id": job_id,
                "url": url.rstrip("/"),
                # HTTP registrations must never supply a local control directory
                # for `serve.sh restart`/`quit`.
                "run_dir": "",
                "state": str(request.get("state") or "registered by hand"),
                "end_time": 0,
                "heartbeat": time.time(),
                # Nothing will write heartbeats for this one; see discover().
                "manual": True,
            }
            try:
                candidate = Backend(record, pool)
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                return 400, {"error": "unusable registration: %s" % exc}
            # Probe before writing. fleetctl once decided a deployment was ready
            # by reading a state string, killed the instance it was replacing,
            # and left a serving gap -- the lesson being that only an answer
            # from the address counts as evidence about the address. Pass
            # "probe": false to register something that is still loading.
            verdict = "skipped"
            if request.get("probe", True):
                verdict = await probe(candidate, self.fleet.args.probe_timeout)
                if verdict != "ok":
                    return 503, {
                        "error": "backend did not answer %s" % PROBE_PATH,
                        "verdict": verdict,
                        "url": record["url"],
                        "hint": 'pass "probe": false to register it anyway',
                    }
            # Re-check and commit under both a fleet-wide asyncio lock and a
            # cross-pool OS flock so concurrent registrations (even across
            # coroutine cancellation or overlapping gateway processes during
            # handover) cannot create duplicate job_ids in different pools.
            other_pool_regs = [
                (name, other_reg)
                for name in self.fleet.pool_names()
                if name != pool
                for other_reg in (registration_path(self.fleet.pool_dir(name), job_id),)
                if other_reg is not None
            ]
            async with _fleet_reg_lock(self.fleet):
                other_pool = _find_other_pool_registration(self.fleet, job_id, pool)
                if other_pool is not None:
                    return 409, {
                        "error": "job %s is already registered in pool %s" % (job_id, other_pool),
                        "job_id": job_id,
                    }
                other = self.fleet.backends.get(job_id)
                if (other is not None and not other.manual) or _is_managed_registration_file(reg):
                    return 409, {
                        "error": "job %s is managed by the fleet directory and cannot be overwritten over HTTP"
                        % job_id,
                        "job_id": job_id,
                    }
                existing = job_id in self.fleet.backends
                try:
                    outcome, detail = await in_thread(
                        _write_manual_registration,
                        reg,
                        record,
                        self.fleet.args.fleet_dir,
                        other_pool_regs,
                    )
                except OSError as exc:
                    return 500, {"error": "could not write registration: %s" % exc}
                if outcome == "other_pool":
                    return 409, {
                        "error": "job %s is already registered in pool %s" % (job_id, detail),
                        "job_id": job_id,
                    }
                if outcome != "ok":
                    return 409, {
                        "error": "job %s is managed by the fleet directory and cannot be overwritten over HTTP"
                        % job_id,
                        "job_id": job_id,
                    }
                # Take effect now rather than at the next sweep, so the caller can
                # send the next request to a fleet that already contains this.
                records = await in_thread(self.fleet.read_registrations)
                self.fleet.discover(records)
            LOG.info(
                "%sbackend registered by hand: %s at %s (probe %s)",
                self.fleet.tag_for(pool),
                job_id,
                record["url"],
                verdict,
            )
            reply = {
                "registered": job_id,
                "url": record["url"],
                "probe": verdict,
                "replaced": existing,
                "backends": sorted(self.fleet.backends),
            }
            if self.fleet.pools:
                reply["pool"] = pool
            return 200, reply

        if path.endswith("/backend/remove"):
            job_id = request.get("job_id")
            # The pool it is registered in, unless the caller says otherwise:
            # a deregistration that does not name one must still find a
            # backend that lives in another pool's directory.
            known = self.fleet.backends.get(job_id) if isinstance(job_id, str) else None
            requested_pool = request.get("pool")
            pool = requested_pool or (known.pool if known is not None else DEFAULT_POOL)
            if not isinstance(pool, str) or not self.fleet.known_pool(pool):
                return 400, {
                    "error": "no such pool",
                    "pool": pool,
                    "known": self.fleet.pool_names(),
                }
            reg = registration_path(self.fleet.pool_dir(pool), job_id)
            if reg is None:
                return 400, {"error": "job_id is not a usable name", "job_id": job_id}
            if known is not None and requested_pool and known.pool != pool:
                return 409, {
                    "error": "job %s is registered in pool %s, not %s" % (job_id, known.pool, pool),
                    "job_id": job_id,
                    "pool": known.pool,
                }
            try:
                initial_kind, initial_stamp = _inspect_registration_file(reg)
            except OSError as exc:
                return 500, {"error": "could not inspect registration: %s" % exc}
            if initial_kind == "missing" and job_id not in self.fleet.backends:
                return 404, {
                    "error": "no such backend",
                    "backend": job_id,
                    "known": sorted(self.fleet.backends),
                }
            if (known is not None and not known.manual) or initial_kind == "managed":
                return 409, {
                    "error": "job %s is managed by the fleet directory and cannot be removed over HTTP"
                    % job_id,
                    "job_id": job_id,
                }
            # Held out of new placement first. Deleting the file alone works,
            # but every conversation pinned here migrates at once and rebuilds
            # a prefix cache it already had; pausing first lets the ones in
            # flight finish where their cache is. Pass "drain": false to take
            # it out immediately.
            drained = False
            initial_backend = self.fleet.backends.get(job_id)
            was_paused = job_id in router.paused
            pause_tokens = getattr(router, "_pause_tokens", None)
            if pause_tokens is None:
                pause_tokens = {}
                router._pause_tokens = pause_tokens
            my_pause_token = None
            keep_pause = False
            commit_started = False

            def _discard_owned_pause():
                if my_pause_token is None:
                    return False
                holders = pause_tokens.get(job_id)
                if not holders or my_pause_token not in holders:
                    return False
                holders.discard(my_pause_token)
                if holders:
                    return False
                pause_tokens.pop(job_id, None)
                router.paused.discard(job_id)
                router.dirty = True
                return True

            async def _rollback_pause():
                if _discard_owned_pause():
                    await save_router_state(self.fleet)

            try:
                if request.get("drain", True):
                    router.paused.add(job_id)
                    if not was_paused or job_id in pause_tokens:
                        my_pause_token = object()
                        pause_tokens.setdefault(job_id, set()).add(my_pause_token)
                    router.dirty = True
                    await save_router_state(self.fleet)
                    drained = True

                current = self.fleet.backends.get(job_id)
                try:
                    current_kind, current_stamp = _inspect_registration_file(reg)
                except OSError as exc:
                    await _rollback_pause()
                    return 500, {"error": "could not inspect registration: %s" % exc}
                if (current is None and current_stamp is None) or (
                    initial_stamp is not None and current_stamp is None
                ):
                    await _rollback_pause()
                    return 404, {"error": "unknown backend: %s" % job_id}
                if (initial_backend is not None and current is not initial_backend) or (
                    current_stamp != initial_stamp
                ):
                    await _rollback_pause()
                    return 409, {
                        "error": "backend %s was replaced concurrently" % job_id,
                        "job_id": job_id,
                    }
                if current is not None and requested_pool and current.pool != pool:
                    await _rollback_pause()
                    return 409, {
                        "error": "job %s is registered in pool %s, not %s"
                        % (job_id, current.pool, pool),
                        "job_id": job_id,
                        "pool": current.pool,
                    }
                if (current is not None and not current.manual) or current_kind == "managed":
                    await _rollback_pause()
                    return 409, {
                        "error": "job %s is managed by the fleet directory and cannot be removed over HTTP"
                        % job_id,
                        "job_id": job_id,
                    }
                still = router.counts([job_id]).get(job_id, 0)
                if drained and not request.get("force"):
                    if job_id not in router.paused:
                        holders = pause_tokens.get(job_id)
                        if holders and my_pause_token is not None:
                            holders.discard(my_pause_token)
                            if not holders:
                                pause_tokens.pop(job_id, None)
                        keep_pause = True
                        return 409, {
                            "error": "backend %s was resumed concurrently" % job_id,
                            "job_id": job_id,
                        }
                    if still:
                        # Confirming 202 draining claims ownership of the pause so no
                        # concurrent cancelled removal can roll it back.
                        pause_tokens.pop(job_id, None)
                        keep_pause = True
                        return 202, {
                            "draining": job_id,
                            "conversations_still_here": still,
                            "message": "held out of new placement; call again with "
                            '"force": true to remove it now, or wait for '
                            "these to finish",
                        }

                async def _commit_and_reconcile():
                    failure = None
                    removed = False
                    rolled_back = False
                    try:
                        async with _fleet_reg_lock(self.fleet):
                            cur = self.fleet.backends.get(job_id)
                            if drained and not request.get("force") and job_id not in router.paused:
                                failure = (
                                    409,
                                    {
                                        "error": "backend %s was resumed concurrently" % job_id,
                                        "job_id": job_id,
                                    },
                                )
                            elif initial_backend is not None and cur is not initial_backend:
                                failure = (
                                    409,
                                    {
                                        "error": "backend %s was replaced concurrently" % job_id,
                                        "job_id": job_id,
                                    },
                                )
                            elif cur is not None and requested_pool and cur.pool != pool:
                                failure = (
                                    409,
                                    {
                                        "error": "job %s is registered in pool %s, not %s"
                                        % (job_id, cur.pool, pool),
                                        "job_id": job_id,
                                        "pool": cur.pool,
                                    },
                                )
                            else:
                                try:
                                    outcome = await in_thread(
                                        _remove_manual_registration,
                                        reg,
                                        self.fleet.args.fleet_dir,
                                        initial_stamp,
                                    )
                                except OSError as exc:
                                    failure = (
                                        500,
                                        {"error": "could not remove registration: %s" % exc},
                                    )
                                else:
                                    if outcome == "managed":
                                        failure = (
                                            409,
                                            {
                                                "error": (
                                                    "job %s is managed by the fleet directory "
                                                    "and cannot be removed over HTTP" % job_id
                                                ),
                                                "job_id": job_id,
                                            },
                                        )
                                    elif outcome == "replaced":
                                        failure = (
                                            409,
                                            {
                                                "error": "backend %s was replaced concurrently"
                                                % job_id,
                                                "job_id": job_id,
                                            },
                                        )
                                    elif outcome == "missing":
                                        failure = (404, {"error": "unknown backend: %s" % job_id})
                                    else:
                                        removed = True
                                        records = await in_thread(self.fleet.read_registrations)
                                        self.fleet.discover(records)
                        if failure is not None:
                            await _rollback_pause()
                            rolled_back = True
                            return failure
                        pause_tokens.pop(job_id, None)
                        router.paused.discard(job_id)
                        router.dirty = True
                        await save_router_state(self.fleet)
                        return None
                    finally:
                        if not removed and not rolled_back:
                            _discard_owned_pause()

                bg_tasks = getattr(self.fleet, "_removal_commit_tasks", None)
                if bg_tasks is None:
                    bg_tasks = set()
                    self.fleet._removal_commit_tasks = bg_tasks
                commit_task = asyncio.create_task(_commit_and_reconcile())
                bg_tasks.add(commit_task)

                def _on_commit_done(fut):
                    bg_tasks.discard(fut)
                    if not fut.cancelled():
                        exc = fut.exception()
                        if exc is not None:
                            LOG.warning("background removal reconciliation failed: %s", exc)

                commit_task.add_done_callback(_on_commit_done)
                commit_started = True
                failure = await asyncio.shield(commit_task)
                if failure is not None:
                    return failure
                keep_pause = True
            finally:
                if not keep_pause and not commit_started:
                    _discard_owned_pause()
            LOG.info(
                "backend deregistered by hand: %s (%d conversations were pinned)", job_id, still
            )
            return 200, {
                "removed": job_id,
                "conversations_moved": still,
                "backends": sorted(self.fleet.backends),
            }

        # /drain
        job_id = request.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            return 400, {"error": "job_id is required"}
        accepting = request.get("accepting")
        if not isinstance(accepting, bool):
            return 400, {"error": "accepting must be true or false"}
        async with _fleet_reg_lock(self.fleet):
            if job_id not in self.fleet.backends:
                return 404, {
                    "error": "no such backend",
                    "backend": job_id,
                    "known": sorted(self.fleet.backends),
                }
            pause_tokens = getattr(router, "_pause_tokens", None)
            if pause_tokens is not None:
                pause_tokens.pop(job_id, None)
            if accepting:
                router.paused.discard(job_id)
            else:
                router.paused.add(job_id)
            router.dirty = True
            paused_snapshot = sorted(router.paused)
            still = router.counts([job_id])[job_id]
        await save_router_state(self.fleet)
        LOG.info(
            "backend %s %s new conversations",
            job_id,
            "accepts" if accepting else "no longer accepts",
        )
        # Conversations already pinned here keep running: this holds a backend
        # out of new placement, it does not evict anybody.
        return 200, {
            "job_id": job_id,
            "accepting": accepting,
            "paused": paused_snapshot,
            "conversations_still_here": still,
        }

    async def proxy(
        self, backend, method, path, headers, rest, body, reader, writer, user, trace, retry_by=0.0
    ):
        # Name the conversation to the backend when the client did not (see
        # with_backend_conversation), so its turns stay on one context rank.
        headers = with_backend_conversation(headers, getattr(trace, "conversation", None))
        timeout = self.fleet.args.upstream_connect_timeout
        expected_epoch = getattr(backend, "health_epoch", 0)
        try:
            up_reader, up_writer = await asyncio.wait_for(
                asyncio.open_connection(backend.host, backend.port), timeout
            )
        except asyncio.TimeoutError as exc:
            # A backend whose listen queue is full drops the SYN instead of
            # refusing it, and the kernel keeps retrying for about two minutes:
            # past the client's own first-event timeout, so a retry on another
            # backend would only reach a client that had already left. As a
            # ConnectionError it takes the same retry path as a refusal.
            raise ConnectionError(f"upstream connect timed out after {timeout:g}s") from exc
        if (
            self.fleet.backends.get(backend.job_id) is not backend
            or getattr(backend, "health_epoch", 0) != expected_epoch
            or not getattr(backend, "healthy", True)
        ):
            up_writer.close()
            raise ConnectionError(
                f"backend {backend.job_id} was replaced or became unhealthy during connect"
            )
        try:
            up_writer.write(self.upstream_head(backend, method, path, headers, user, trace))
            pump = None
            if body is not None:
                # Already read in full, to identify the conversation. Forward it
                # in one piece; there is nothing left for a pump to carry.
                if body:
                    up_writer.write(body)
                await up_writer.drain()
                # Copy it, if this backend is being mirrored. After the real
                # request is on the wire, so the served request is never made
                # to wait for the copy, and as a task so a slow target cannot
                # hold up the response either. Only the buffered path can be
                # mirrored: a streamed body has already been handed to the
                # pump, and teeing it would mean holding an upload the gateway
                # deliberately refuses to hold.
                # One copy per target, each its own task. tuple() because the
                # list is shared state: an auto-disable between two of these
                # create_task calls mutates it, and iterating the live list
                # would then skip or double a target mid-request.
                for target in tuple(self.fleet.mirrors.get(backend.job_id) or ()):
                    spawn(mirror_request(self.fleet, target, method, path, headers, body, user))
            else:
                # Not buffered, so nothing here understands the body. The pump
                # runs until the client stops sending or the response finishes,
                # which serves content-length and chunked alike.
                if rest:
                    if trace is not None:
                        trace.request_body_consumed = True
                    up_writer.write(rest)
                await up_writer.drain()
                # Counted rather than passed over in silence: a mirror that
                # quietly covers some of the traffic and not the rest is a
                # measurement nobody can interpret, and the reason -- chunked,
                # no content-length, or past --max-body-buffer -- is invisible
                # from the far side.
                if backend.job_id in self.fleet.mirrors:
                    self.fleet.mirror_stats["skipped_unbuffered"] += 1
                pump = asyncio.create_task(relay(reader, up_writer, trace))
            try:
                if pump is not None:
                    # A streamed request body: the client socket is in active
                    # use, so its EOF is not a signal -- half of these uploads
                    # end exactly that way. No retry_by either: the body has
                    # been spent on this backend and cannot be sent again.
                    return await self.relay_response(backend, up_reader, writer, trace)

                # Buffered request: the body has been read in full, so the
                # client has nothing left to send and a read on its socket can
                # only resolve when it disconnects. That makes the socket a
                # free abandonment signal for precisely the window where the
                # gateway is otherwise blind -- blocked on the backend's first
                # byte, which on a saturated instance is minutes away. Without
                # this, a client that times out and hangs up leaves its request
                # occupying the backend's queue until that first byte arrives,
                # and every retry it sends queues behind the abandoned one.
                #
                # Caveat, documented rather than solved: a client that
                # half-closes (shutdown(SHUT_WR) after the request, reading
                # the response on the other direction) reads as abandonment
                # here. None of this deployment's clients do that.
                relay_task = asyncio.create_task(
                    self.relay_response(backend, up_reader, writer, trace, retry_by)
                )
                watcher = asyncio.create_task(reader.read(1))
                try:
                    done, _ = await asyncio.wait(
                        {relay_task, watcher}, return_when=asyncio.FIRST_COMPLETED
                    )
                    # When both finish in the same tick, the response verdict
                    # wins: a client that closed right after reading the whole
                    # response is a completed request, not an abandoned one.
                    if relay_task in done:
                        return relay_task.result()
                    stray = b""
                    try:
                        stray = watcher.result()
                    except OSError:
                        pass  # a reset is the same statement as a close
                    raise ClientAbandoned(
                        "client %s while %s had yet to answer"
                        % ("sent bytes mid-response" if stray else "hung up", backend.url)
                    )
                finally:
                    for task in (relay_task, watcher):
                        await settle(task)
            finally:
                if pump is not None:
                    await settle(pump)
        finally:
            await close(up_writer)

    def upstream_head(self, backend, method, path, headers, user, trace=None):
        # The request line is forwarded verbatim, which is what keeps the
        # gateway independent of the Anthropic surface the backend happens to
        # register. /v1/messages, /v1/messages/count_tokens and every Message
        # Batches route reach the backend without this file naming them, and a
        # route added later needs no change here. The only paths the gateway
        # claims for itself are under /_gateway/.
        lines = [
            "%s %s HTTP/1.1" % (method, path),
            "Host: %s" % format_host_header(backend.host, backend.port),
            # Close framing gives non-SSE responses an unambiguous EOF.
            # SSE responses are decoded and reframed below.
            "Connection: close",
            "Accept-Encoding: identity",
            "X-Gateway-User: %s" % user,
        ]
        if trace is not None:
            # The id this request has in the gateway's access log, and which
            # try this is. The backend records both beside the request, so a
            # retry's two records join to one gateway line and the access log
            # joins to the backend's trace without matching on timestamps.
            lines.append("X-Gateway-Request-Id: %s" % trace.rid)
            lines.append("X-Gateway-Attempt: %d" % trace.attempt)
        for name, value in headers:
            if name.lower() in STRIP_REQUEST_HEADERS:
                continue
            lines.append("%s: %s" % (name, value))
        return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")

    async def relay_response(self, backend, up_reader, writer, trace, retry_by=0.0):
        """Relay the backend's answer to the client.

        `retry_by` (a unix time, 0 for never) is how long a server error may
        still be handed back to the caller as UpstreamAnswered, for another
        backend to retry, instead of being relayed. Only until then: a server
        error that took longer than that is more likely about the request than
        about the backend, and retrying it would double a slow failure.
        """
        head, rest = await read_head(up_reader)
        if head is None:
            raise ConnectionError("upstream closed before sending a response")
        status_line, headers = parse_response_head(head)
        parts = status_line.split(" ")
        if len(parts) < 2:
            raise ConnectionError("malformed upstream status line")
        status = parts[1]
        # Recorded before anything can fail downstream. The backend's own view
        # of the request is the first thing a post-mortem wants, and it used to
        # be discarded the moment the relay threw.
        trace.upstream_status = status
        if retry_by and status in RETRY_STATUSES and time.time() <= retry_by:
            held, state = await hold_answer(up_reader, rest, headers)
            if state == "whole":
                raise UpstreamAnswered(status, head + b"\r\n\r\n" + held)
            if state == "broken":
                raise UpstreamAnswered(status, None)
            # Too long or too slow to be a refusal: relay it after all,
            # starting with what has been read already.
            rest = held
        content_type = header_value(headers, "content-type") or ""
        content_encoding = header_value(headers, "content-encoding") or ""
        transfer_encoding = header_value(headers, "transfer-encoding") or ""
        encodings = [
            value.strip().lower() for value in transfer_encoding.split(",") if value.strip()
        ]
        # Only SSE is reframed, and only SSE gets a terminal event appended.
        # Batch results come back as application/x-ndjson and count_tokens as
        # application/json, so both take the verbatim path below untouched.
        is_sse = "text/event-stream" in content_type.lower()
        supported_transfer = not encodings or encodings == ["chunked"]

        # Reframing an encoding the gateway does not decode would mix an
        # unencoded injected event into that stream. Accept-Encoding: identity
        # prevents content encoding for the normal server; retain raw relay as a
        # safe fallback for encoded bodies or unknown transfer codings.
        if not is_sse or content_encoding.lower() not in ("", "identity") or not supported_transfer:
            await write_client(writer, head + b"\r\n\r\n" + rest)
            relayed = len(rest)
            # The head is on the client's socket from here on, so a failure can
            # be neither retried nor answered with a 502: both put a second
            # status line into a response the client is partway through. A
            # body that is not SSE has no terminal event to append either, so
            # the ending left is closing the connection short of the length or
            # final chunk the head framed, which the client reads as a failure.
            try:
                while True:
                    chunk = await read_upstream(up_reader, RELAY_CHUNK)
                    if not chunk:
                        return status
                    await write_client(writer, chunk)
                    relayed += len(chunk)
            except OSError as exc:
                side = error_side(exc)
                if side == "client_write":
                    LOG.warning(
                        "could not deliver body side=%s after %d byte(s): %s [%s]",
                        side,
                        relayed,
                        exc,
                        trace.detail(),
                    )
                    return status + "?"
                LOG.warning(
                    "upstream %s failed mid-body side=%s after %d byte(s); "
                    "closing the client connection: %s [%s]",
                    backend.url,
                    side,
                    relayed,
                    exc,
                    trace.detail(),
                )
                await close(writer)
                return status + "!"

        await write_client(writer, rewrite_sse_head(status_line, headers))
        source = BufferedUpstream(up_reader, rest)
        tracker = SseTracker()
        trace.tracker = tracker
        # The head is already on the wire, so a framing failure from here on
        # cannot become a 502: writing error_response would put a second HTTP
        # head inside a response the client is already reading. Degrade to the
        # truncated-stream path instead and let the terminal-event injection
        # below give the client a valid end to the stream.
        clean_end = False
        try:
            if "chunked" in encodings:
                clean_end = await relay_chunked_sse(source, writer, tracker)
            else:
                content_length = header_value(headers, "content-length")
                if content_length is None:
                    clean_end = await relay_close_delimited_sse(source, writer, tracker)
                else:
                    try:
                        length = int(content_length)
                    except ValueError:
                        length = -1
                    if length < 0:
                        clean_end = False
                    else:
                        clean_end = await relay_sized_sse(source, writer, tracker, length)
        # The response head is already on the wire, so a failure from here on
        # cannot become a 502 -- that would put a second HTTP head inside a
        # body the client is reading. OSError covers an upstream that dies
        # mid-stream, which is the common case during a handover. Both degrade
        # to the truncated path so the terminal event below closes the stream.
        #
        # side= is the whole point of the tag: this block reads the backend AND
        # writes the client, so the old unconditional "upstream framing failed"
        # was a guess that happened to be wrong every time the client was the
        # end that left.
        except (ValueError, OSError) as exc:
            LOG.warning(
                "sse relay stopped side=%s: %s [%s]",
                error_side(exc),
                exc,
                trace.detail(),
            )
            LOG.debug("last data line before failure: %s", tracker.preview())
            clean_end = False

        # Deliberately its own try. Everything below writes to the client, so
        # it can raise -- and it used to raise straight past this function into
        # the caller's handler, which appended exactly the second HTTP head the
        # block above exists to prevent. That went unnoticed only because the
        # client socket was already broken in every observed case, so the stray
        # 502 head was discarded by the kernel instead of corrupting a stream
        # the client was still reading. It also mislabelled the request 502
        # when the backend had in fact answered it, which made the access log
        # blame the serving job for client-side disconnects.
        try:
            if not tracker.terminal:
                ending = "clean end" if clean_end else "truncated upstream framing"
                LOG.warning(
                    "stream reached %s without message_stop or [DONE]; injecting error [%s]",
                    ending,
                    trace.detail(),
                )
                await emit_sse_payload(writer, tracker, SSE_ROTATED)
                status += "!"
            await write_client(writer, b"0\r\n\r\n")
        except (ValueError, OSError) as exc:
            # The client is gone; there is nobody left to tell. Record that the
            # ending never landed and let the caller log a delivered-partially
            # status rather than a backend failure.
            LOG.warning(
                "could not deliver stream ending side=%s: %s [%s]",
                error_side(exc),
                exc,
                trace.detail(),
            )
            status += "?"
        return status


async def relay(reader, writer, trace=None):
    """Pump the client's request body into the backend."""
    try:
        while True:
            chunk = await reader.read(RELAY_CHUNK)
            if not chunk:
                break
            if trace is not None:
                trace.request_body_consumed = True
            writer.write(chunk)
            await writer.drain()
    except asyncio.CancelledError:
        # Routine: the response finished first and proxy() cancels the pump.
        pass
    except (ConnectionError, OSError) as exc:
        # Not routine, and previously invisible -- this handler was a bare
        # `pass`. A client that dies mid-upload leaves the backend holding a
        # truncated request body, and the backend's reaction to that reads like
        # a server-side bug with nothing in the log to contradict it.
        if trace is not None:
            trace.request_body_error = "%s: %s" % (type(exc).__name__, exc)
        LOG.debug("request body pump failed: %s", exc)


async def respond(writer, payload):
    try:
        writer.write(payload)
        await writer.drain()
    except (ConnectionError, OSError):
        pass
    await close(writer)


async def settle(task):
    """Be done with a helper task: cancel it if it still runs, and take its outcome.

    Taking the outcome matters for a task that has already failed. An exception
    that nobody asks for is reported at garbage collection as "Task exception
    was never retrieved", with a traceback that reads like a crash. In `proxy`,
    the client watcher fails like that whenever the client resets in the same
    tick in which the response finishes.
    """
    if task.done():
        if not task.cancelled():
            task.exception()
        return
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, OSError, ValueError):
        pass
