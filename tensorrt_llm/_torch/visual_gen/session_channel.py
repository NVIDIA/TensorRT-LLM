# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The client's state of one open session."""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, InvalidStateError
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Deque, Dict, List, NamedTuple, Optional, Tuple

import torch

from tensorrt_llm._torch.visual_gen.session_protocol import ResultType, SessionResultMessage
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.session_errors import SessionEnded, SessionError

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.pipeline import SessionCapabilities
    from tensorrt_llm.visual_gen.session import SessionResult


@dataclass
class _HostReaders:
    count: int = 0
    return_slot: Optional[Callable[[], None]] = None


@contextmanager
def hold_host_outputs(result: SessionResult) -> Iterator[Dict[str, torch.Tensor]]:
    """Hold a host result for a bounded read, such as a socket write.

    Enter before requesting the next result. Finish all reads, including reads
    through derived views, before leaving this scope. Treat each view as read-only.
    The worker can close the session during the read. Each session has its own
    pool, so the views keep the host storage valid after the channel drops its mapping.
    This does not extend the lifetime of the public result.
    """
    hold = result._slot_hold
    if hold is None:
        raise SessionError("a host read requires a result that holds a delivery slot")
    channel = hold.channel
    with channel._lock:
        caps = channel.capabilities
        if (
            hold.device is not None
            or caps is None
            or any(stream.placement != "host" for stream in caps.streams)
        ):
            raise SessionError("a host read requires host streams only")
        # Read the views before the channel can unmap the pool or return this slot.
        outputs = result.outputs
        readers = channel._host_readers.setdefault(hold.slot_id, _HostReaders())
        readers.count += 1
    try:
        yield outputs
    finally:
        outputs.clear()
        with channel._lock:
            readers.count -= 1
            send = None
            if readers.count == 0:
                del channel._host_readers[hold.slot_id]
                if channel._closed is None:
                    send = readers.return_slot
        if send is not None:
            send()


class PendingSubmit(NamedTuple):
    """The one submit operation in progress: whether it carries queued values,
    and the admission future the caller waits on (result: advance index;
    exception: rejection; cancelled: the caller gave up before the reply)."""

    queued: bool
    admission: Future


def _lost_results_error(error: Optional[str], reason: str, dropped: int) -> str:
    """The terminal error of a session the worker closed for ``reason`` while the
    client still had ``dropped`` results to read; ``error`` is what the terminal
    said before."""
    earlier = [] if error in (None, reason) else [error]
    lost = (
        "1 unread result was discarded"
        if dropped == 1
        else f"{dropped} unread results were discarded"
    )
    return "; ".join(earlier + [reason, lost])


class SessionChannel:
    """Coordinator side of one session: the hand-off point between the main
    thread (the public ``VisualGenSession`` calls) and the client's background
    thread (which dispatches the worker's replies here). Twelve members, one per
    fact, each described at its field below.
    """

    def __init__(self, session_id: int):
        self.session_id = session_id
        # The open reply: the capabilities on success, the open error otherwise. Set
        # once, never replaced, so it is read without the lock; its own state is atomic.
        self._opened: Future[SessionCapabilities] = Future()
        # Guards every member below: which operations exist and that they agree.
        self._lock = threading.Lock()
        # The client's mapping of the delivery slots, slots[slot_id][stream], from a
        # successful open until the session ends. Scoped host reads keep their views.
        self._slots: Optional[List[Dict[str, torch.Tensor]]] = None
        # Each slot can have active readers after the caller requests the next result.
        self._host_readers: Dict[int, _HostReaders] = {}
        # One CUDA event per slot, for exactly as long as the mapping, when a
        # stream lives in device memory: recorded on the caller's stream as a
        # slot is returned, so the worker's next write waits for the caller's reads.
        self._return_events: Optional[List[torch.cuda.Event]] = None
        # One event per copy() still possibly running, recorded on the stream the
        # clone was queued on. The end of the session waits for them before the
        # mapping is dropped, which unmaps the storage under any read still queued.
        self._copy_events: List[torch.cuda.Event] = []
        # None until a close begins; then the close operation. Completes on the
        # worker's confirmation, or with the sticky failure if the worker group died.
        self._closed: Optional[Future] = None
        # The one submit in flight: input name plus the admission reply. Set until
        # its caller finishes, so a second submit is refused meanwhile.
        self._submit: Optional[PendingSubmit] = None
        # The one read in flight. A fresh future per wait: the dispatcher completes it
        # when the queue changes; the reader re-arms under the lock, never missing one.
        self._reader: Optional[Future] = None
        # Unread stream entries in order: MEDIA and TERMINAL from the worker, then
        # one client-local ENDED or CLOSED entry. Bounded by the slot count plus two.
        self._results: Deque[SessionResultMessage] = deque()
        # Lockstep only: media the worker owes the client and the client has not
        # taken, from the initial result and each admission. advance() refuses while > 0.
        self._lockstep_due = 0

    # ---- derived views

    @property
    def capabilities(self) -> Optional[SessionCapabilities]:
        fut = self._opened
        if fut.done() and not fut.cancelled() and fut.exception() is None:
            return fut.result()
        return None

    @property
    def slots(self) -> List[Dict[str, torch.Tensor]]:
        """The client's mapping of the delivery slots, ``slots[slot_id][stream]``.
        Only while the session is open: raises ``RuntimeError`` otherwise. Read
        without the lock, by a result builder inside ``take``'s critical section
        and by a result building its views, which can find the session ended."""
        slots = self._slots
        if slots is None:
            raise RuntimeError(f"session {self.session_id} is not open")
        return slots

    def return_slot(self, slot_id: int, send: Callable[[], None]) -> None:
        """Send the slot return after the last host reader finishes."""
        with self._lock:
            readers = self._host_readers.get(slot_id)
            if readers is not None:
                readers.return_slot = send
                return
        send()

    def record_return(self, slot_id: int, stream: torch.cuda.Stream) -> None:
        """Record slot ``slot_id``'s return event on ``stream``, behind the device
        reads the caller queued there, so the worker's next write of the slot
        waits for them. Does nothing when the session has no device-placed stream
        or is over."""
        # Under the lock the end of the session drops the events under: the
        # worker hands the same events to its next session, and a record made
        # after this session ended would replace that session's.
        with self._lock:
            events = self._return_events
            if events is not None:
                events[slot_id].record(stream)

    def record_copy(self, stream: torch.cuda.Stream) -> None:
        """Fence the clone just queued on ``stream`` from a result's slot: the end
        of the session waits for it before it unmaps the slots. Does nothing when
        the session is over."""
        with self._lock:
            if self._slots is None:
                return
            self._copy_events = [e for e in self._copy_events if not e.query()]
            event = torch.cuda.Event()
            event.record(stream)
            self._copy_events.append(event)

    def wait_open(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Block until the worker answered the open; the capabilities, or the open
        error raised."""
        return self._opened.result(timeout)

    def wait_open_async(self) -> "asyncio.Future":
        """The open reply as a future of the running event loop."""
        return asyncio.wrap_future(self._opened)

    def on_open(self, callback: Callable[[Optional[BaseException]], None]) -> None:
        """Run ``callback`` once the open is answered, at once if it already was:
        with ``None`` on success, else with the open error."""

        def done(fut: Future) -> None:
            if fut.cancelled():
                callback(RuntimeError("open cancelled"))
            else:
                callback(fut.exception())

        self._opened.add_done_callback(done)

    @property
    def failure(self) -> Optional[BaseException]:
        """The sticky worker failure, if the worker group is gone."""
        close = self._closed
        if close is not None and close.done() and not close.cancelled():
            return close.exception()
        return None

    @property
    def lease_lost(self) -> Optional[str]:
        """Why views over the slots are no longer usable; ``None`` while they are.
        Set as soon as a close has begun, requested or worker-initiated."""
        close = self._closed
        if close is None:
            return None
        failure = self.failure
        return str(failure) if failure is not None else f"session {self.session_id} is closed"

    def closing(self) -> Optional[Future]:
        """The close operation, if one has begun."""
        return self._closed

    def unread_media(self) -> bool:
        with self._lock:
            return any(m.type is ResultType.MEDIA for m in self._results)

    def lockstep_due(self) -> int:
        with self._lock:
            return self._lockstep_due

    def _lockstep(self) -> bool:
        caps = self.capabilities
        return caps is not None and caps.lockstep

    # ---- opening (background thread)

    def open_succeeded(
        self,
        capabilities: SessionCapabilities,
        slots: List[Dict[str, torch.Tensor]],
        return_events: Optional[List[torch.cuda.Event]] = None,
    ) -> None:
        with self._lock:
            self._slots = slots
            self._return_events = return_events
            if capabilities.lockstep and capabilities.initial_result:
                self._lockstep_due = 1
        self._complete(self._opened, capabilities)

    def open_failed(self, error: Exception) -> None:
        self._complete(self._opened, error=error)
        with self._lock:
            close = self._closed
        if close is not None:
            self._complete(close, None)  # a close requested while opening: nothing to send

    # ---- results

    def deliver(self, message: SessionResultMessage) -> None:
        with self._lock:
            close = self._closed
            if (close is not None and close.done()) or (
                self._results and self._results[-1].type is ResultType.CLOSED
            ):
                return  # after the end: a stray
            self._results.append(message)
            reader = self._reader
        self._notify(reader)

    def reserve_read(self) -> None:
        with self._lock:
            if self._reader is not None:
                raise SessionError("a result request is already in progress on this session")
            self._reader = Future()

    def release_read(self) -> None:
        with self._lock:
            self._reader = None

    def take(
        self,
        build: Callable[[SessionResultMessage], Any],
        expected_index: Any = None,
    ) -> Any:
        """One step of a reserved read. Returns the built result,
        ``ResultType.ENDED`` when the stream has ended, or ``None`` when nothing
        is readable yet; in that
        case the wakeup is armed in the same critical section, so a delivery,
        close or failure landing afterwards is never missed by the following
        ``notification()``. Raises the sticky failure or ``SessionEnded`` after an
        explicit close. With ``expected_index`` (an advance), media at the head
        carrying another advance index raises ``SessionError`` before anything is
        taken, so the head stays readable. Builds under the lock, so the mapping
        cannot be torn down meanwhile."""
        with self._lock:
            failure = self.failure
            if failure is not None:
                raise failure
            if not self._results:
                if self._closed is not None:
                    raise SessionEnded(f"session {self.session_id} is closed")
                if self._reader is not None and self._reader.done():
                    self._reader = Future()  # re-armed with the predicate still false
                return None
            head = self._results[0]
            if head.type is ResultType.CLOSED:
                raise SessionEnded(f"session {self.session_id} is closed")
            if head.type is ResultType.ENDED:
                return ResultType.ENDED
            if (
                expected_index is not None
                and head.type is ResultType.MEDIA
                and head.advance_index != expected_index
            ):
                raise SessionError(
                    f"advance() admitted index {expected_index} but the next result is advance "
                    f"{head.advance_index}; the worker broke result ordering"
                )
            result = build(head)
            self._results.popleft()
            if head.type is ResultType.TERMINAL:
                self._results.appendleft(
                    SessionResultMessage.end(self.session_id, ResultType.ENDED)
                )
            elif head.type is ResultType.MEDIA and self._lockstep_due > 0:
                self._lockstep_due -= 1
            return result

    def notification(self) -> Future:
        """The future to await before the next ``take``: whatever ``take`` armed
        when it found nothing readable. Never re-armed here: a completed one
        means something changed since, and the next ``take`` sees it."""
        with self._lock:
            if self._reader is None:
                raise SessionError("no read is reserved")
            return self._reader

    def _notify(self, reader: Optional[Future]) -> None:
        if reader is not None:
            self._complete(reader, None)

    # ---- admission

    def reserve_submit(self, queued: bool, for_advance: bool = False) -> Future:
        """Register the one submit in progress, which carries queued values or
        live ones only; returns its admission future. For
        an advance, also refuse while an earlier result is still owed; the check
        and the reservation are one step."""
        with self._lock:
            failure = self.failure
            if failure is not None:
                raise failure
            if self._closed is not None:
                raise SessionEnded(f"session {self.session_id} is closed")
            if self._submit is not None:
                raise SessionError("a submit is already in progress on this session")
            if for_advance and self._lockstep_due:
                raise SessionError(
                    f"{self._lockstep_due} earlier result(s) are unread; take them through results() "
                    "before calling advance()"
                )
            fut: Future = Future()
            self._submit = PendingSubmit(queued, fut)
            return fut

    def plan_advance(self) -> Optional[Future]:
        """Start an advance under a reserved read: ``None`` when the head of the
        stream is already a terminal (take it, submit nothing), else the
        admission future of the reserved submit. Sticky failure first; an ended
        or explicitly closed stream ends the call; a retained terminal is
        claimable even after a graceful worker close; only then does a close
        prevent a new submit."""
        with self._lock:
            failure = self.failure
            if failure is not None:
                raise failure
            head = self._results[0] if self._results else None
            if head is not None and head.type in (ResultType.CLOSED, ResultType.ENDED):
                raise SessionEnded(f"session {self.session_id} has ended")
            if head is not None and head.type is ResultType.TERMINAL:
                return None
            if self._closed is not None:
                raise SessionEnded(f"session {self.session_id} is closed")
            if self._submit is not None:
                raise SessionError("a submit is already in progress on this session")
            if self._lockstep_due:
                raise SessionError(
                    f"{self._lockstep_due} earlier result(s) are unread; take them through results() "
                    "before calling advance()"
                )
            fut: Future = Future()
            self._submit = PendingSubmit(True, fut)
            return fut

    def admitted(self, index: Optional[int], error: Optional[Exception]) -> None:
        """The worker's answer to the one pending submit (background thread)."""
        with self._lock:
            pending = self._submit
            if pending is None:
                logger.warning(
                    f"DiffusionClient: admission for session {self.session_id} with no submit pending"
                )
                return
            if error is None and pending.queued and self._lockstep():
                self._lockstep_due += 1  # owed from now on, whether or not the caller still waits
            # Completed under the lock: either the caller still owns the future
            # and retires the record when done, or it had cancelled and the
            # record retires here, with the reply. No window between the two.
            if not self._complete(pending.admission, index, error):
                self._submit = None

    def withdraw_submit(self, fut: Future) -> None:
        """A reserved submit that was never sent (refused locally): the record
        goes, nothing is owed, no index moved."""
        with self._lock:
            pending = self._submit
            if pending is not None and pending.admission is fut:
                self._submit = None

    def release_submit(self, fut: Future) -> None:
        """The caller of the submit that owns ``fut`` is done with it. A reply
        already received retires the record; a caller leaving before the reply
        marks it cancelled and the reply retires it."""
        with self._lock:
            pending = self._submit
            if pending is None or pending.admission is not fut:
                return
            if fut.done() and not fut.cancelled():
                self._submit = None
                return
            fut.cancel()

    # ---- close and failure

    def request_close(self) -> Tuple[Future, bool]:
        """The client closes: discard the unread stream, settle the submit in
        progress, expire the leases. Returns the close operation and whether this
        call began it (the caller then arranges the one close command)."""
        with self._lock:
            if self._closed is not None:
                # Already closing or closed (a worker-initiated close may have
                # retained a terminal): the client's close still discards the stream.
                if self.failure is None and not (
                    self._results and self._results[-1].type is ResultType.CLOSED
                ):
                    self._results.clear()
                    self._results.append(
                        SessionResultMessage.end(self.session_id, ResultType.CLOSED)
                    )
                return self._closed, False
            self._closed = Future()
            self._results.clear()
            self._results.append(SessionResultMessage.end(self.session_id, ResultType.CLOSED))
            self._lockstep_due = 0
            pending, self._submit = self._submit, None
            reader = self._reader
        if pending is not None:
            self._complete(pending.admission, error=SessionEnded("session closed"))
        self._notify(reader)
        return self._closed, True

    def worker_closed(self, reason: Optional[str] = None) -> None:
        """The worker confirmed (or initiated) the close. Media still unread is
        dropped with its mappings; a terminal is kept unless the client had
        closed; the close operation completes. When the worker closed on its
        own for ``reason`` and media was dropped, the kept terminal becomes an
        error that says so and how many results were lost."""
        with self._lock:
            if self._closed is None:
                self._closed = Future()
                dropped = sum(1 for m in self._results if m.type is ResultType.MEDIA)
                kept = [
                    m for m in self._results if m.type in (ResultType.ENDED, ResultType.TERMINAL)
                ]
                if dropped and reason is not None:
                    kept = [
                        replace(m, error=_lost_results_error(m.error, reason, dropped))
                        if m.type is ResultType.TERMINAL
                        else m
                        for m in kept
                    ]
                self._results.clear()
                self._results.extend(kept)
            self._lockstep_due = 0
            pending, self._submit = self._submit, None
            reader = self._reader
            slots, self._slots = self._slots, None
            self._return_events = None
            copies, self._copy_events = self._copy_events, []
            close = self._closed
        self._unmap(slots, copies)
        if pending is not None:
            self._complete(pending.admission, error=SessionEnded("session closed"))
        self._complete(close, None)
        self._notify(reader)

    def fail(self, error: Exception) -> None:
        """The worker group is gone. Unless the session already ended gracefully,
        the close operation fails with ``error`` (sticky), every waiter is woken
        with it and the mappings are released. Never raises."""
        with self._lock:
            close = self._closed
            if close is not None and close.done():
                return  # already over
            if close is None:
                self._closed = close = Future()
            # Published inside the critical section: from here every reader and
            # every caller sees the failure, never a graceful close in progress.
            self._complete(close, error=error)
            self._results.clear()
            self._lockstep_due = 0
            pending, self._submit = self._submit, None
            reader = self._reader
            slots, self._slots = self._slots, None
            self._return_events = None
            copies, self._copy_events = self._copy_events, []
        self._unmap(slots, copies)
        # The opening completes after the close outcome: a close callback that
        # fires on it finds the failure already recorded and cannot soften it.
        self._complete(self._opened, error=error)
        if pending is not None:
            self._complete(pending.admission, error=error)
        self._notify(reader)

    @staticmethod
    def _unmap(
        slots: Optional[List[Dict[str, torch.Tensor]]], copies: List[torch.cuda.Event]
    ) -> None:
        """Drop the mapping of the slots once the copies queued from it have run.
        Dropping it unmaps the storage, and the runtime does not wait for device
        work still reading it. Never raises."""
        try:
            for event in copies:
                event.synchronize()
        except RuntimeError as e:
            logger.warning(f"a copy of a session result did not finish before its slots went: {e}")
        del slots

    @staticmethod
    def _complete(fut: Future, value: Any = None, error: Optional[BaseException] = None) -> bool:
        """Complete a future the other side may have cancelled or completed."""
        try:
            if error is not None:
                fut.set_exception(error)
            else:
                fut.set_result(value)
            return True
        except InvalidStateError:
            return False
