# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Background ADP senders and rank-zero retirement dispatch."""

from __future__ import annotations

import collections
import os
import threading
import time
from typing import Any, Callable, Optional

import zmq

from tensorrt_llm.logger import logger

from ._direct_codec import (
    FRAME_DIRECT_ACK,
    FRAME_DIRECT_RESPONSES,
    FRAME_FALLBACK_ACK,
    FRAME_FALLBACK_RESPONSES,
    FRAME_RETIRE_ACK,
    FRAME_RETIRE_CLIENT_IDS,
    _estimate_batch_bytes,
    decode_response_item,
    encode_response_item,
    is_terminal_response,
    pack_direct_frame,
    response_item_sequence,
    unpack_direct_frame,
)
from ._offload_session import (
    _close_zmq,
    assert_non_wildcard_tcp_endpoint,
    offload_tcp_keepalive_socket_options,
    read_signed_manifest,
)
from .ipc import CLOSE_LINGER_MS, HmacVerificationError
from .utils import OffloadWorkerConfig


class _PendingAcks:
    """Track terminal delivery on the sender thread without scanning all requests.

    All entries have the same timeout, so insertion order is also expiry order.
    PPW acceptance and rank-zero retirement are separate delivery boundaries.
    """

    def __init__(self, timeout_s: float, limit: int = 65536) -> None:
        self._timeout_s = timeout_s
        self._limit = limit
        self._pending: dict[int, dict[int, float]] = {}
        self._count = 0

    def __bool__(self) -> bool:
        return bool(self._pending)

    def lanes(self) -> tuple[int, ...]:
        return tuple(self._pending)

    def track(self, lane: int, ids: list[int]) -> None:
        if self._count + len(ids) > self._limit:
            raise RuntimeError("Too many direct responses awaiting acknowledgement")
        pending = self._pending.setdefault(lane, {})
        deadline = time.monotonic() + self._timeout_s
        for cid in ids:
            if cid not in pending:
                pending[cid] = deadline
                self._count += 1

    def confirm(self, lane: int, ids: list[int]) -> list[int]:
        pending = self._pending.get(lane)
        if not pending:
            return []
        confirmed = [cid for cid in ids if type(cid) is int and pending.pop(cid, None) is not None]
        self._count -= len(confirmed)
        if not pending:
            del self._pending[lane]
        return confirmed

    def check_deadline(self) -> None:
        now = time.monotonic()
        for lane, pending in self._pending.items():
            if now >= next(iter(pending.values())):
                raise TimeoutError(f"Direct ACK timed out on lane {lane} ({len(pending)} pending)")


_RANK_ZERO = -1
_FALLBACK = -2
_MAX_ACTIVE_STREAMS = 65536


def _advance_sequence(
    sequences: dict[int, int], rsp: Any, finished: list[int], *, received: int | None = None
) -> int:
    """Assign a sequence on send or check it on receipt. Only open streams need state."""
    cid = rsp.client_id
    if cid is None:  # ADP dummy requests have no client waiter.
        return 1
    expected = sequences.get(cid, 1)
    if received is not None and received != expected:
        raise RuntimeError(
            f"Fallback response sequence mismatch for client {cid}: "
            f"expected {expected}, got {received}"
        )
    if is_terminal_response(rsp):
        sequences.pop(cid, None)
        finished.append(cid)
    else:
        if expected == 1 and len(sequences) >= _MAX_ACTIVE_STREAMS:
            raise RuntimeError("Too many active direct response streams")
        sequences[cid] = expected + 1
    return expected


class DirectPostprocSender:
    """Bounded, zero-pickle daemon ZMQ PUSH sender for per-ADP direct push and Rank-0 control."""

    def __init__(
        self,
        cfg: OffloadWorkerConfig,
        rank: int,
        *,
        max_queue_size: int = 2048,
        max_queue_bytes: int = 64 << 20,
        enqueue_timeout_s: float = 30.0,
        send_timeout_ms: int = 5000,
        sndhwm: int = 4096,
        wait_timeout_s: float = 60.0,
        on_error: Optional[Callable[[Exception], None]] = None,
        on_retire_client_ids: Optional[Callable[[list[int]], None]] = None,
        rank0_control_addr: Optional[tuple[str, bytes]] = None,
        auto_start: bool = True,
    ) -> None:
        if max_queue_size <= 0 or max_queue_bytes <= 0:
            raise ValueError("max_queue_size and max_queue_bytes must be > 0")
        self._cfg, self._rank = cfg, rank
        self._wait_s, self._send_ms, self._sndhwm = wait_timeout_s, send_timeout_ms, sndhwm
        self._max_q, self._max_b, self._enq_s = max_queue_size, max_queue_bytes, enqueue_timeout_s
        self._on_error, self._on_retire = on_error, on_retire_client_ids
        self._ctrl_addr, self._ctrl_hmac = rank0_control_addr or (None, None)
        self._ppw_addrs: Optional[list[str]] = None
        self._ppw_manifest_sig: Optional[tuple[int, int, int]] = None
        self._last_manifest_check = 0.0
        # Queue carries (is_fallback, responses, est_bytes) so encoding + HMAC run off the GPU thread.
        self._q: collections.deque[tuple[bool, list[tuple[int, Any]], int]] = collections.deque()
        self._q_bytes, self._stop, self._error, self._cv = 0, False, None, threading.Condition()
        self._acks = _PendingAcks(wait_timeout_s)
        # Each client maps to one fixed lane, even when the socket reconnects.
        self._next_sequence: dict[int, int] = {}
        self._drain_deadline: Optional[float] = None
        self._abandon_dequeue: bool = False
        self._started: bool = False
        self._thread = threading.Thread(
            target=self._loop, name=f"adp_direct_ppw_r{rank}", daemon=True
        )
        if auto_start:
            self.start()

    def start(self) -> None:
        with self._cv:
            if self._stop:
                raise RuntimeError("DirectPostprocSender is closed")
            if self._started:
                return
            self._started = True
        self._thread.start()

    @property
    def error(self) -> Optional[Exception]:
        return self._error

    def _manifest_sig(self) -> Optional[tuple[int, int, int]]:
        try:
            st = os.stat(self._cfg.direct_ppw_endpoints_file)
            return (st.st_ino, st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _effective_send_deadline(self) -> float:
        live_dl = time.monotonic() + (self._send_ms / 1000.0)
        drain_dl = self._drain_deadline
        return min(live_dl, drain_dl) if drain_dl is not None else live_dl

    def _ensure_ppw_addrs(self) -> list[str]:
        if self._ppw_addrs is not None:
            return self._ppw_addrs
        dl, ep, err_msg, c = time.monotonic() + self._wait_s, None, None, self._cfg
        if self._drain_deadline is not None:
            dl = min(dl, self._drain_deadline)
        attempted = False
        while not attempted or time.monotonic() < dl:
            attempted = True
            if os.path.isfile(c.direct_ppw_endpoints_file):
                try:
                    sig = self._manifest_sig()
                    ep, _ = read_signed_manifest(
                        c.direct_ppw_endpoints_file,
                        auth_key=c.auth_key,
                        expected_deployment_id=c.deployment_id,
                        expected_session_nonce=c.session_nonce,
                        purpose="manifest:direct_ppw",
                    )
                    self._ppw_manifest_sig = sig
                    self._last_manifest_check = time.monotonic()
                    break
                except (OSError, ValueError, HmacVerificationError) as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
            if self._stop:
                raise RuntimeError(
                    "DirectPostprocSender closed while waiting for PPW manifest"
                    + (f": {err_msg}" if err_msg else "")
                )
            time.sleep(0.05)
        if ep is None or not ep.get("ppw_direct_addrs"):
            raise RuntimeError(
                f"DirectPostprocSender failed loading {c.direct_ppw_endpoints_file}: {err_msg}"
            )
        self._ppw_addrs = list(ep["ppw_direct_addrs"])
        return self._ppw_addrs

    def _maybe_reload_ppw_socks(
        self, ctx: zmq.Context, ppw_socks: list[zmq.Socket], *, force: bool = False
    ) -> tuple[list[zmq.Socket], set[int]]:
        """Reload PPW endpoints when the manifest changes (e.g. coordinator restart).

        Lane count must remain fixed across reload so client_id % num_ppw never
        re-buckets in-flight work. Only lanes whose address changed are closed
        and reconnected so live unchanged lanes keep their sockets.
        """
        now = time.monotonic()
        if not force and now - self._last_manifest_check < 0.5:
            return ppw_socks, set()
        self._last_manifest_check = now
        sig = self._manifest_sig()
        if sig is None or (not force and sig == self._ppw_manifest_sig):
            return ppw_socks, set()
        c = self._cfg
        try:
            ep, _ = read_signed_manifest(
                c.direct_ppw_endpoints_file,
                auth_key=c.auth_key,
                expected_deployment_id=c.deployment_id,
                expected_session_nonce=c.session_nonce,
                purpose="manifest:direct_ppw",
            )
        except (OSError, ValueError, HmacVerificationError):
            return ppw_socks, set()
        new_addrs = list(ep.get("ppw_direct_addrs") or [])
        self._ppw_manifest_sig = sig
        if not new_addrs or new_addrs == self._ppw_addrs:
            return ppw_socks, set()
        old_addrs = self._ppw_addrs
        assert old_addrs is not None
        if len(new_addrs) != len(old_addrs) or len(new_addrs) != len(ppw_socks):
            raise RuntimeError(
                f"DirectPostprocSender manifest lane count changed from "
                f"{len(old_addrs)} to {len(new_addrs)}; fixed lane count required"
            )
        changed = {i for i, (a, b) in enumerate(zip(old_addrs, new_addrs)) if a != b}
        if changed.intersection(self._acks.lanes()):
            raise RuntimeError("PPW changed with unacknowledged terminal responses")
        opened: dict[int, zmq.Socket] = {}
        try:
            for i in sorted(changed):
                opened[i] = self._open_dealer(ctx, new_addrs[i])
        except Exception:
            for s in opened.values():
                s.close(linger=0)
            raise
        new_socks = list(ppw_socks)
        for i, s in opened.items():
            try:
                new_socks[i].close(linger=0)
            except Exception:
                pass
            new_socks[i] = s
        self._ppw_addrs = new_addrs
        logger.info(
            f"[RANK {self._rank}] DirectPostprocSender reconnected "
            f"{len(changed)}/{len(new_socks)} replacement PPW endpoint(s)"
        )
        return new_socks, changed

    def _fail(self, exc: Exception) -> None:
        with self._cv:
            self._error, self._q_bytes = self._error or exc, 0
            self._q.clear()
            on_err = self._on_error
            self._cv.notify_all()
        logger.error(f"[RANK {self._rank}] DirectPostprocSender failed: {exc}")
        if on_err is not None:
            try:
                on_err(exc)
            except Exception:
                pass

    def _open_dealer(self, ctx: zmq.Context, addr: str) -> zmq.Socket:
        s = ctx.socket(zmq.DEALER)
        try:
            s.setsockopt(zmq.LINGER, CLOSE_LINGER_MS)
            s.setsockopt(zmq.SNDHWM, self._sndhwm)
            s.setsockopt(zmq.RCVHWM, max(4096, self._sndhwm))
            s.setsockopt(zmq.SNDTIMEO, self._send_ms)
            # Do not silently queue frames into a disconnected peer.
            s.setsockopt(zmq.IMMEDIATE, 1)
            if addr.startswith("tcp://"):
                for opt_k, opt_v in offload_tcp_keepalive_socket_options().items():
                    s.setsockopt(opt_k, opt_v)
            s.connect(addr)
        except Exception:
            s.close(linger=0)
            raise
        return s

    def _open_ppw_sockets(self, ctx: zmq.Context, addrs: list[str]) -> list[zmq.Socket]:
        socks: list[zmq.Socket] = []
        try:
            for addr in addrs:
                socks.append(self._open_dealer(ctx, addr))
        except Exception:
            for s in socks:
                s.close(linger=0)
            raise
        return socks

    def _drain_direct_acks(
        self, ppw_socks: list[zmq.Socket], ctrl_sock: Optional[zmq.Socket]
    ) -> None:
        if not self._acks:
            return
        confirmed = []
        for lane in self._acks.lanes():
            if lane < 0:
                assert ctrl_sock is not None and self._ctrl_hmac is not None
                sock, key = ctrl_sock, self._ctrl_hmac
            else:
                sock, key = ppw_socks[lane], self._cfg.direct_ppw_hmac
            while True:
                try:
                    raw = sock.recv(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                try:
                    ft, ids = unpack_direct_frame(raw, key)
                except Exception as exc:
                    logger.warning(f"Invalid direct ACK on lane {lane}: {exc}")
                    continue
                if not isinstance(ids, list):
                    continue
                # Both rank-zero ACK types share the control socket.
                if lane < 0:
                    if ft == FRAME_RETIRE_ACK:
                        self._acks.confirm(_RANK_ZERO, ids)
                    elif ft == FRAME_FALLBACK_ACK:
                        self._acks.confirm(_FALLBACK, ids)
                elif ft == FRAME_DIRECT_ACK:
                    confirmed.extend(self._acks.confirm(lane, ids))
        self._acks.check_deadline()
        if confirmed:
            self._retire_accepted(confirmed, ctrl_sock)

    def _sock_send_noblock(self, sock: zmq.Socket, frame: bytes) -> None:
        sock.send(frame, flags=zmq.NOBLOCK)

    def _send_bounded(self, sock: zmq.Socket, frame: bytes) -> None:
        try:
            self._sock_send_noblock(sock, frame)
            return
        except zmq.Again:
            pass
        dl = self._effective_send_deadline()
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLOUT)
        while True:
            rem_ms = int((dl - time.monotonic()) * 1000)
            if rem_ms <= 0:
                raise zmq.Again("Resource temporarily unavailable")
            events = dict(poller.poll(timeout=rem_ms))
            if sock in events and (events[sock] & zmq.POLLOUT):
                try:
                    self._sock_send_noblock(sock, frame)
                    return
                except zmq.Again:
                    continue

    def _retire_accepted(
        self, accepted_finished: list[int], ctrl_sock: Optional[zmq.Socket]
    ) -> None:
        if not accepted_finished:
            return
        with self._cv:
            on_retire = self._on_retire
        if on_retire is not None:
            on_retire(accepted_finished)
        elif ctrl_sock is not None and self._ctrl_hmac is not None:
            self._send_bounded(
                ctrl_sock,
                pack_direct_frame(FRAME_RETIRE_CLIENT_IDS, accepted_finished, self._ctrl_hmac),
            )

            self._acks.track(_RANK_ZERO, accepted_finished)
        else:
            raise RuntimeError("No rank-zero retirement handler")

    def _process_batch(
        self,
        ctx: zmq.Context,
        is_fb: bool,
        responses: list[tuple[int, Any]],
        ppw_socks: list[zmq.Socket],
        ctrl_sock: Optional[zmq.Socket],
    ) -> list[zmq.Socket]:
        if is_fb:
            if ctrl_sock is None or self._ctrl_hmac is None:
                raise RuntimeError("Missing rank-zero fallback connection")
            finished: list[int] = []
            body = []
            for rid, rsp in responses:
                sequence = _advance_sequence(self._next_sequence, rsp, finished)
                body.append(encode_response_item(rid, rsp, sequence=sequence))
            frame = pack_direct_frame(FRAME_FALLBACK_RESPONSES, body, self._ctrl_hmac)
            del body
            self._send_bounded(ctrl_sock, frame)
            if finished:
                self._acks.track(_FALLBACK, finished)
            return ppw_socks

        if not ppw_socks:
            addrs = self._ensure_ppw_addrs()
            ppw_socks = self._open_ppw_sockets(ctx, addrs)
        else:
            ppw_socks, _ = self._maybe_reload_ppw_socks(ctx, ppw_socks)

        num_ppw = len(ppw_socks)
        k = self._cfg.direct_ppw_hmac
        buckets: list[Optional[list[list[Any]]]] = [[] for _ in range(num_ppw)]
        lane_finished: list[list[int]] = [[] for _ in range(num_ppw)]
        for rid, rsp in responses:
            if (cid := getattr(rsp, "client_id", None)) is None:
                continue
            w = cid % num_ppw
            b = buckets[w]
            assert b is not None
            sequence = _advance_sequence(self._next_sequence, rsp, lane_finished[w])
            b.append(encode_response_item(rid, rsp, sequence=sequence))
        del responses

        pending_frames: dict[int, bytes] = {}
        for w in range(num_ppw):
            b = buckets[w]
            buckets[w] = None
            if b:
                pending_frames[w] = pack_direct_frame(FRAME_DIRECT_RESPONSES, b, k)
                del b
        del buckets

        try:
            for attempt in range(2):
                # First try non-blocking delivery on every unsent lane so writable
                # lanes proceed without blocking behind a full/stalled lane.
                for w in list(pending_frames):
                    try:
                        self._sock_send_noblock(ppw_socks[w], pending_frames[w])
                        del pending_frames[w]
                        if fin := lane_finished[w]:
                            self._acks.track(w, fin)
                    except zmq.Again:
                        pass
                if not pending_frames:
                    break

                # Poll ONLY unsent lanes together under one bounded deadline.
                dl = self._effective_send_deadline()
                while pending_frames:
                    rem_ms = int((dl - time.monotonic()) * 1000)
                    if rem_ms <= 0:
                        break
                    poller = zmq.Poller()
                    sock_to_lane: dict[zmq.Socket, int] = {}
                    for w in pending_frames:
                        s = ppw_socks[w]
                        poller.register(s, zmq.POLLOUT)
                        sock_to_lane[s] = w
                    events = dict(poller.poll(timeout=rem_ms))
                    if not events:
                        break
                    for s, mask in events.items():
                        if not (mask & zmq.POLLOUT):
                            continue
                        w = sock_to_lane[s]
                        frame = pending_frames.get(w)
                        if frame is None:
                            continue
                        try:
                            self._sock_send_noblock(s, frame)
                            del pending_frames[w]
                            if fin := lane_finished[w]:
                                self._acks.track(w, fin)
                        except zmq.Again:
                            pass

                if not pending_frames:
                    break
                if attempt == 0:
                    ppw_socks, changed = self._maybe_reload_ppw_socks(ctx, ppw_socks, force=True)
                    if changed & pending_frames.keys():
                        continue
                raise zmq.Again("Resource temporarily unavailable")
        finally:
            # Retire only finals confirmed by PPW FRAME_DIRECT_ACK.
            try:
                self._drain_direct_acks(ppw_socks, ctrl_sock)
            except Exception:
                if not pending_frames:
                    raise
        return ppw_socks

    def _wait_pending_acks(
        self, ppw_socks: list[zmq.Socket], ctrl_sock: Optional[zmq.Socket]
    ) -> None:
        deadline = self._effective_send_deadline()
        while self._acks:
            self._drain_direct_acks(ppw_socks, ctrl_sock)
            if not self._acks:
                return
            remaining = int((deadline - time.monotonic()) * 1000)
            if remaining <= 0:
                raise TimeoutError(
                    "Unacknowledged terminal responses during direct sender shutdown"
                )
            poller = zmq.Poller()
            for lane in self._acks.lanes():
                sock = ctrl_sock if lane < 0 else ppw_socks[lane]
                assert sock is not None
                poller.register(sock, zmq.POLLIN)
            poller.poll(timeout=min(remaining, 50))

    def _loop(self) -> None:
        ctx, ppw_socks, ctrl_sock, failed = zmq.Context(), [], None, False
        try:
            if self._ctrl_addr is not None:
                ctrl_sock = self._open_dealer(ctx, self._ctrl_addr)
            while True:
                if self._acks:
                    self._drain_direct_acks(ppw_socks, ctrl_sock)
                with self._cv:
                    while (
                        not self._q
                        and not self._stop
                        and self._error is None
                        and not self._abandon_dequeue
                    ):
                        if self._acks:
                            self._cv.wait(timeout=0.01)
                            break
                        self._cv.wait()
                    if (
                        self._abandon_dequeue
                        or self._error is not None
                        or (self._stop and not self._q)
                    ):
                        failed = self._error is not None or self._abandon_dequeue
                        if not failed and self._acks:
                            self._cv.release()
                            try:
                                self._wait_pending_acks(ppw_socks, ctrl_sock)
                            finally:
                                self._cv.acquire()
                        return
                    if not self._q:
                        continue
                    is_fb, responses, est_b = self._q.popleft()
                    self._q_bytes -= est_b
                    self._cv.notify_all()
                ppw_socks = self._process_batch(ctx, is_fb, responses, ppw_socks, ctrl_sock)
                del responses
        except Exception as exc:
            failed = True
            self._fail(RuntimeError(f"DirectPostprocSender send failed: {exc}"))
        finally:
            self._next_sequence.clear()
            socks = ppw_socks + ([ctrl_sock] if ctrl_sock else [])
            _close_zmq(socks, ctx, linger=0 if failed else None)

    def _enqueue_batch(self, is_fallback: bool, responses: list[tuple[int, Any]]) -> None:
        est_b = _estimate_batch_bytes(responses)
        dl, terr = time.monotonic() + self._enq_s, None
        with self._cv:
            if not self._started:
                raise RuntimeError("DirectPostprocSender has not been started")
            while self._error is None and not self._stop:
                if len(self._q) < self._max_q and (
                    not self._q or self._q_bytes + est_b <= self._max_b
                ):
                    break
                self._cv.notify_all()
                if (rem := dl - time.monotonic()) <= 0:
                    terr = TimeoutError(
                        f"DirectPostprocSender queue full ({len(self._q)}/{self._max_q}, "
                        f"{self._q_bytes}/{self._max_b}B)"
                    )
                    break
                self._cv.wait(timeout=rem)
            if terr is None:
                if self._error is not None:
                    raise self._error
                if self._stop:
                    raise RuntimeError("DirectPostprocSender is closed")
                self._q.append((is_fallback, responses, est_b))
                self._q_bytes += est_b
                self._cv.notify_all()
        if terr is not None:
            self._fail(terr)
            raise terr

    def send_responses(self, responses: list[tuple[int, Any]]) -> None:
        if responses:
            self._enqueue_batch(False, responses)

    def send_fallback_responses(self, responses: list[tuple[int, Any]]) -> None:
        if responses:
            self._enqueue_batch(True, responses)

    def close(self, timeout_s: float = 5.0) -> Optional[Exception]:
        with self._cv:
            self._stop = True
            started = self._started
            if self._drain_deadline is None:
                self._drain_deadline = time.monotonic() + max(0.0, timeout_s)
            self._cv.notify_all()
        if started and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        if started and self._thread.is_alive():
            with self._cv:
                self._abandon_dequeue = True
                self._q.clear()
                self._q_bytes = 0
                self._on_error = None
                self._on_retire = None
                self._cv.notify_all()
                err = self._error
            if err is not None:
                return err
            return TimeoutError(
                f"DirectPostprocSender rank {self._rank} did not drain within {timeout_s:.1f}s"
            )
        with self._cv:
            self._on_error = None
            self._on_retire = None
            return self._error


class Rank0DirectControlServer:
    """Rank-0 zero-pickle receiver for peer retirements and launcher fallback responses."""

    def __init__(
        self,
        bind_ip: str,
        *,
        on_retire: Optional[Callable[[list[int]], None]] = None,
        on_fallback: Optional[Callable[[list[tuple[int, Any]]], None]] = None,
        on_fatal: Optional[Callable[[Exception], None]] = None,
    ) -> None:
        endpoint = f"tcp://{bind_ip}:*"
        assert_non_wildcard_tcp_endpoint(endpoint)
        self.hmac_key, self._ctx = os.urandom(32), zmq.Context()
        self._sock: Optional[zmq.Socket] = None
        self._fatal_error: Optional[Exception] = None
        self._fallback_sequences: dict[int, int] = {}
        try:
            sock = self._ctx.socket(zmq.ROUTER)
            sock.setsockopt(zmq.ROUTER_MANDATORY, 1)
            self._sock = sock
            sock.setsockopt(zmq.LINGER, 0)
            sock.bind(endpoint)
            self.address: str = sock.getsockopt_string(zmq.LAST_ENDPOINT)
            self._on_retire, self._on_fallback, self._on_fatal = on_retire, on_fallback, on_fatal
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._loop, name="rank0_direct_control", daemon=True
            )
            self._thread.start()
        except Exception:
            _close_zmq([self._sock] if self._sock is not None else [], self._ctx, linger=0)
            self._sock = None
            raise

    @property
    def fatal_error(self) -> Optional[Exception]:
        return self._fatal_error

    def set_handlers(
        self,
        on_retire: Callable[[list[int]], None],
        on_fallback: Callable[[list[tuple[int, Any]]], None],
        *,
        on_fatal: Optional[Callable[[Exception], None]] = None,
    ) -> None:
        self._on_retire, self._on_fallback = on_retire, on_fallback
        if on_fatal is not None:
            self._on_fatal = on_fatal

    def _latch_fatal(self, exc: Exception) -> None:
        if self._fatal_error is None:
            self._fatal_error = exc
        self._stop.set()
        logger.error(f"Rank0DirectControlServer fatal dispatch failure: {exc}")
        if self._on_fatal is not None:
            try:
                self._on_fatal(exc)
            except Exception:
                pass

    def _publish_fallback(self, body: list[list[Any]]) -> bytes | None:
        """Validate the entire batch before publishing it to the launcher."""
        if self._on_fallback is None:
            raise RuntimeError("Missing rank-zero fallback handler")
        decoded = []
        finished: list[int] = []
        for item in body:
            sequence = response_item_sequence(item)
            rid, rsp = decode_response_item(item)
            _advance_sequence(self._fallback_sequences, rsp, finished, received=sequence)
            decoded.append((rid, rsp))
        if decoded:
            self._on_fallback(decoded)
        if finished:
            return pack_direct_frame(FRAME_FALLBACK_ACK, finished, self.hmac_key)
        return None

    def _loop(self) -> None:
        assert self._sock is not None
        poller = zmq.Poller()
        poller.register(self._sock, zmq.POLLIN)
        try:
            while not self._stop.is_set():
                if not poller.poll(timeout=50):
                    continue
                while not self._stop.is_set():
                    try:
                        parts = self._sock.recv_multipart(flags=zmq.NOBLOCK)
                        if len(parts) != 2:
                            continue
                        identity, raw = parts
                    except zmq.Again:
                        break
                    try:
                        ftype, body = unpack_direct_frame(raw, self.hmac_key)
                        if ftype == FRAME_RETIRE_CLIENT_IDS:
                            cids = [int(cid) for cid in body]
                        elif ftype == FRAME_FALLBACK_RESPONSES:
                            cids = None
                        else:
                            continue
                    except Exception as exc:
                        logger.warning(f"Rank 0 dropped invalid control frame: {exc}")
                        continue

                    try:
                        if cids is not None and self._on_retire is not None:
                            self._on_retire(cids)
                            receipt = pack_direct_frame(FRAME_RETIRE_ACK, cids, self.hmac_key)
                        elif cids is None:
                            receipt = self._publish_fallback(body)
                        else:
                            continue
                        if receipt is not None:
                            self._sock.send_multipart([identity, receipt], flags=zmq.NOBLOCK)
                    except Exception as dispatch_exc:
                        self._latch_fatal(dispatch_exc)
                        return
        finally:
            self._fallback_sequences.clear()
            _close_zmq([self._sock], self._ctx, linger=0)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
