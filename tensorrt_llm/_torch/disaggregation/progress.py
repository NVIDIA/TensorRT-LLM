# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wakes the executor's idle pacing when disaggregated transfer work progresses.

While a KV transfer is pending and the executor loop has nothing else to do, the loop waits in
``DisaggTransferCoordinator.pace_idle``. :data:`TRANSFER_PROGRESS` ends that wait. It is rung by:

- the threads that advance transfers, when a session finishes or fails, or a settlement or
  cancellation arrives;
- the request queue, when an item is put on it;
- the resource governor's queue, when a request is put on it in this process; one that comes
  from another process arrives on a ZeroMQ socket, whose descriptor the doorbell watches instead;
- an executor's fence helper thread, when a CUDA fence its loop polls completes.

Each executor also registers deadlines that it re-checks each iteration, under a token of its own:
two executors of a process may pace at once, and only an executor's own waits end at its deadlines.
Under the same token each executor has its own fence helper, and a ring stream of its own on each
device that no other work of the process shares: one executor's fence never waits for another's,
and no other work waits for a fence.

A ring only counts, with no system call, unless the loop is waiting. The loop snapshots the count
before its polls, then arms the doorbell, re-checks the count and parks only if nothing rang since
the snapshot. A ring before the arm shows in the count, and a ring after it writes an eventfd that
the parked wait polls. The wait sleeps in the kernel without holding the GIL.

Nothing rings until the executor starts pacing on progress (:meth:`TransferProgress.start`), so a
process whose executor keeps the fixed sleep is unchanged.
"""

import atexit
import heapq
import os
import queue
import select
import sys
import threading
import time
from typing import Callable, Optional, Set

# poll(2) takes its timeout as a C int of milliseconds, and CPython refuses a longer one with
# OverflowError. A wait for a deadline further away polls this long at most, and the loop's next
# pace waits again.
_POLL_MAX_MS = 2**31 - 1

# The fixed idle pacing's sleep, which a wait takes instead of parking while another thread of
# this process parks on the doorbell.
_FIXED_PACE_S = 0.001


class TransferProgress:
    """A ring count and an eventfd for the executor's idle pacing, with deadlines it wakes up by."""

    def __init__(self) -> None:
        self._fd: Optional[int] = None
        self._poller = None
        self._lock = threading.Lock()
        # Held by the one thread parked in wait(): the poll set and the armed flag are one per
        # process, and two executors of one process may pace at once.
        self._park = threading.Lock()
        # Each executor's deadlines (wake_by): by its token, then by their source.
        self._deadlines: dict[object, dict[str, float]] = {}
        self._rings = 0
        self._armed = False
        # Each executor's fence helper (ring_after), by its token: the queue its thread takes the
        # fences from, and the thread.
        self._helpers: dict[object, tuple[queue.SimpleQueue, threading.Thread]] = {}
        # Each executor's ring-stream slot, by its token: its ring stream on a device is the
        # private stream of the slot's purpose (_ring_stream), which the process keeps. Slots of
        # released executors, free once their fences have rung, go to later executors first.
        self._slots: dict[object, int] = {}
        self._free_slots: list[int] = []
        self._slots_made = 0
        # The ring streams, by executor token and device, whose last fence's completion event could
        # not be recorded after the stream waited for the fence (ring_after): nothing tells when
        # that stream is clear.
        self._unmarked: Set[tuple[object, int]] = set()
        # Whether stop() runs at exit, which one registration covers for every helper.
        self._stops_at_exit = False
        self._relay: Optional[Callable[[], None]] = None
        # Descriptors whose readiness ends a parked wait as a ring does (watch).
        self._watched: Set[int] = set()

    @staticmethod
    def supported() -> bool:
        """Whether this platform has the eventfd and poll the doorbell waits on."""
        return hasattr(os, "eventfd") and hasattr(select, "poll")

    def start(self) -> bool:
        """Turn the doorbell on for this process.

        Returns:
            Whether the executor can pace on progress here: False without
            eventfd, or when it cannot open one (out of descriptors) or poll
            it, so the caller keeps the fixed sleep.
        """
        with self._lock:
            if self._fd is None and self.supported():
                try:
                    fd = os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC)
                except OSError:
                    return False
                registered = False
                try:
                    poller = select.poll()
                    poller.register(fd, select.POLLIN)
                    registered = True
                except OSError:
                    return False
                finally:
                    if not registered:
                        os.close(fd)
                self._poller = poller
                self._fd = fd
            return self._fd is not None

    @property
    def started(self) -> bool:
        """Whether :meth:`start` turned the doorbell on in this process."""
        return self._fd is not None

    def rings(self) -> int:
        """The ring count, for :meth:`wait`'s ``since``."""
        return self._rings

    def fileno(self) -> int:
        """The eventfd a parked wait polls, for a poll set that also holds other sources."""
        if self._fd is None:
            raise ValueError("the doorbell is not started")
        return self._fd

    def set_relay(self, relay: Optional[Callable[[], None]]) -> None:
        """While set, each ring also calls ``relay``, from the ringing thread.

        A follower rank's group pace sets it, so its progress reaches the rank
        whose wait ends the group's pace.
        """
        self._relay = relay

    def watch(self, fd: int) -> None:
        """End a parked wait when ``fd`` turns readable, as a ring would; no-op until started.

        For a queue whose puts come from another process and so ring nothing in
        this one: the resource governor's ZeroMQ socket, whose descriptor turns
        readable when a request arrives. Call it, and :meth:`unwatch`, from the
        thread that waits.
        """
        if self._poller is None or fd in self._watched:
            return
        self._poller.register(fd, select.POLLIN)
        self._watched.add(fd)

    def unwatch(self, fd: int) -> None:
        """Stop ending waits on ``fd`` (:meth:`watch`); a no-op for one not watched."""
        if fd not in self._watched:
            return
        self._watched.discard(fd)
        if self._poller is not None:
            self._poller.unregister(fd)

    def ring(self) -> None:
        """Count a ring, and end the wait if one is parked; no-op until started."""
        if self._fd is None:
            return
        # Concurrent rings may count once between them; a waiter only needs the count to change.
        self._rings += 1
        if self._armed:
            os.eventfd_write(self._fd, 1)
        relay = self._relay
        if relay is not None:
            relay()

    def ring_after(self, event, owner: object) -> None:
        """Ring once a recorded CUDA event completes, without waiting for it on this thread.

        A side stream waits for the event and records a blocking-sync event, which a helper thread
        synchronizes on (releasing the GIL, asleep in the driver) before it rings. No stream waits
        on the GIL. Each executor (``owner``) has its own helper, which takes its fences in order,
        and its own side stream on each device: a private stream, not one from PyTorch's pool,
        whose streams go round to every ``torch.cuda.Stream()`` of the process. One executor's
        fence never waits behind another's, on the GPU or in a helper, and no other work waits
        behind a fence.

        Args:
            event: A recorded ``torch.cuda.Event``; None rings nothing.
            owner: The executor's token, as :meth:`wake_by` takes it.

        Raises:
            RuntimeError: ``owner``'s helper thread could not start; its next fence tries again.
                A CUDA error from the stream's wait or the event's record raises too; after the
                wait, ``owner``'s ring stream is kept from later executors (:meth:`release`) until
                a later fence of ``owner``'s on the same device records its event.
        """
        if self._fd is None or event is None:
            return
        import torch

        device = torch.cuda.current_device()
        stream = self._ring_stream(owner, device)
        done = torch.cuda.Event(blocking=True)
        stream.wait_event(event)
        try:
            done.record(stream)
        except RuntimeError:
            # The stream now waits for the fence with no event after it to tell when it is clear.
            with self._lock:
                self._unmarked.add((owner, device))
            raise
        with self._lock:
            # This event completes after every earlier wait of the stream, so its ring tells; it
            # says nothing of the owner's ring stream on another device.
            self._unmarked.discard((owner, device))
        self._ring_when_done(done, owner)

    def _ring_stream(self, owner: object, device: int):
        """``owner``'s ring stream on ``device``: the private stream of its slot.

        ``owner``'s first fence takes a slot, the lowest that a released executor left free, or a
        new one; it keeps it until :meth:`release`. ``private_stream`` keeps each stream for the
        process's life, so a rebind's new token takes the old token's stream back instead of
        adding one.
        """
        from tensorrt_llm._torch.modules.multi_stream_utils import private_stream

        with self._lock:
            slot = self._slots.get(owner)
            if slot is None:
                if self._free_slots:
                    slot = heapq.heappop(self._free_slots)
                else:
                    slot, self._slots_made = self._slots_made, self._slots_made + 1
                self._slots[owner] = slot
        return private_stream(device, f"kv_transfer_ring_{slot}")

    def _ring_when_done(self, done, owner: object) -> None:
        """Hand ``done`` (anything with ``synchronize()``) to ``owner``'s helper, which rings after it.

        The fence goes on the queue under the lock that ``stop`` and ``release`` take to detach it,
        so it is queued before their None, or on a new helper's queue. ``owner``'s first fence, or
        its first after them, starts its helper.
        """
        with self._lock:
            helper = self._helpers.get(owner)
            if helper is None:
                fences = queue.SimpleQueue()
                thread = threading.Thread(
                    target=self._ring_after_fences,
                    args=(fences,),
                    name="kv-transfer-fences",
                    daemon=True,
                )
                # Published only once it runs: a start that fails (no thread left to start) leaves
                # no queue that nothing reads, and ``owner``'s next fence tries again; no other
                # executor's helper is touched.
                thread.start()
                helper = self._helpers[owner] = (fences, thread)
                if not self._stops_at_exit:
                    # At exit, end every helper at its next fence: none is then writing while the
                    # interpreter finalizes.
                    atexit.register(self.stop)
                    self._stops_at_exit = True
            helper[0].put(done)

    def stop(self, timeout: Optional[float] = None) -> None:
        """End every executor's fence helper once it has rung after the fences queued before.

        An executor's later fence starts a new helper.

        Args:
            timeout: Seconds to wait for the helpers to end, all within it; None does not wait.
        """
        with self._lock:
            helpers = list(self._helpers.values())
            self._helpers = {}
        for fences, _ in helpers:
            fences.put(None)
        if timeout is not None:
            until = time.monotonic() + timeout
            for _, thread in helpers:
                thread.join(max(until - time.monotonic(), 0.0))

    def release(self, owner: object) -> None:
        """End ``owner``'s fence helper once it has rung after the fences queued before.

        For an executor whose loop has exited; a later fence of ``owner`` starts a new helper.
        ``owner``'s ring-stream slot goes back for a later executor once that helper has rung
        after those fences, when no work of ``owner``'s is left on its streams. Without a helper
        to ring them (its start failed, or ``stop`` ended it), or after a fence whose completion
        event could not be recorded (:meth:`ring_after`) and no later fence of ``owner``'s on the
        same device recorded one, nothing tells when its streams are clear, and the slot is not
        reused. Does not wait.
        """
        with self._lock:
            helper = self._helpers.pop(owner, None)
            slot = self._slots.pop(owner, None)
            unmarked = [key for key in self._unmarked if key[0] == owner]
            if unmarked:
                self._unmarked.difference_update(unmarked)
                slot = None  # the helper then ends as stop's end ends it, and frees nothing
        if helper is not None:
            helper[0].put(slot)

    def _ring_after_fences(self, fences: queue.SimpleQueue) -> None:
        """Ring after each fence in turn, until the end that ``stop`` or ``release`` queues.

        A fence that fails rings too, and the thread goes on to the next: the loop's own poll
        finds the error. ``stop``'s end is None. ``release``'s is the released executor's slot,
        if it took one that may be reused, which is free once the fences before it have rung;
        else None.
        """
        while True:
            done = fences.get()
            if done is None:
                return
            if isinstance(done, int):
                with self._lock:
                    heapq.heappush(self._free_slots, done)
                return
            try:
                done.synchronize()
            except Exception as error:
                if sys.is_finalizing():
                    return
                from tensorrt_llm.logger import logger

                logger.debug(f"KV transfer fence failed ({error!r}); ringing for the loop's poll")
            self.ring()

    def wake_by(self, deadline: float, owner: object, slot: str) -> None:
        """End ``owner``'s pacing waits by ``deadline`` (``time.monotonic()``); no-op until started.

        Two executors of a process may pace on its one doorbell, so a deadline
        belongs to an executor (``owner``, that executor's token) and to one
        source of its deadlines (``slot``, such as its clock events or its
        control drain), and it replaces that slot's previous one. Only the
        owner's own waits and group pace see it (:meth:`wait`,
        :meth:`next_deadline`, :meth:`drop_deadlines`), and a passed one stays
        until one of them takes it or the owner replaces it.
        """
        if self._fd is None:
            return
        with self._lock:
            self._deadlines.setdefault(owner, {})[slot] = deadline

    def next_deadline(self, owner: object) -> Optional[float]:
        """The earliest deadline ``owner`` registered by :meth:`wake_by`, or None.

        A group pace waits on more than this doorbell, so it ends by the
        deadline itself rather than in :meth:`wait`.
        """
        with self._lock:
            slots = self._deadlines.get(owner)
            return min(slots.values()) if slots else None

    def drop_deadlines(self, now: float, owner: object) -> None:
        """Drop ``owner``'s registered deadlines up to ``now``.

        A group pace that ended by them calls it, as :meth:`wait` takes the
        ones due for a single rank; an executor's loop drops all of its own
        as it exits.
        """
        with self._lock:
            self._take_due(owner, now)

    def _take_due(self, owner: object, now: float) -> bool:
        """Drop ``owner``'s deadlines up to ``now``, under the lock; whether there were any."""
        slots = self._deadlines.get(owner)
        if not slots:
            return False
        due = [slot for slot, deadline in slots.items() if deadline <= now]
        for slot in due:
            del slots[slot]
        if not slots:
            del self._deadlines[owner]
        return bool(due)

    def wait(
        self, since: int, timeout: Optional[float], poller=None, ready=None, owner: object = None
    ) -> bool:
        """Park until a ring after ``since``, for at most ``timeout`` seconds.

        Arms the doorbell, then re-checks the count: a ring after ``since`` either shows in the
        count or writes the eventfd that the parked wait polls, so none is lost. One thread of the
        process parks at a time; another that waits meanwhile (a second executor's loop) sleeps
        the fixed pacing's 1 ms instead, within ``timeout``.

        Args:
            since: The count (:meth:`rings`) the caller's polls have seen.
            timeout: Seconds to wait at most; None waits for a ring or ``owner``'s deadline alone.
            poller: A ``select.poll`` holding :meth:`fileno` and other sources (a group's leader
                rank adds its followers' connections); the wait then also ends when one is ready.
            ready: A list that gets the descriptors of ``poller``'s other sources that the poll
                found ready, so that the caller reads only those.
            owner: The executor whose deadlines (:meth:`wake_by`) bound the wait, and which
                the wait takes once passed. Another executor's never end it.

        Returns:
            Whether a ring after ``since``, or a write to the eventfd (a group follower's relay
            on this node), ended the wait. A watched descriptor (:meth:`watch`) that turned
            readable counts as a ring. Another source of ``poller`` ends it too, returning
            False. A deadline of ``owner``'s that has passed ends it at once.
        """
        if self._deadlines.get(owner):
            asked = time.monotonic()
            with self._lock:
                # Read once the lock is held: time spent waiting for it is not waited again, for a
                # deadline or for the caller's timeout.
                now = time.monotonic()
                due = 0.0 if self._take_due(owner, now) else None
                slots = self._deadlines.get(owner)
                if due is None and slots:
                    due = min(slots.values()) - now
            if timeout is not None:
                timeout -= now - asked
            if due is not None:
                timeout = due if timeout is None else min(timeout, due)
        if not self._park.acquire(blocking=False):
            # Another thread of this process is parked on the doorbell (a second executor): it holds
            # the poll set and the armed flag, so this one paces as the fixed sleep does.
            time.sleep(_FIXED_PACE_S if timeout is None else min(max(timeout, 0.0), _FIXED_PACE_S))
            return self._rings != since
        try:
            self._armed = True
            try:
                if self._rings != since:
                    return True
                if poller is None:
                    poller = self._poller
                assert poller is not None, "wait() needs a poller or a started doorbell"
                events = poller.poll(
                    -1 if timeout is None else min(max(timeout, 0.0) * 1000.0, _POLL_MAX_MS)
                )
            finally:
                self._armed = False
            written = False
            for fd, event in events:
                if fd == self._fd:
                    try:
                        written = os.eventfd_read(self._fd) > 0
                    except BlockingIOError:
                        pass
                elif fd in self._watched:
                    if event & select.POLLNVAL:
                        # Closed while watched: it can never turn readable again.
                        self.unwatch(fd)
                    else:
                        self._rings += 1
                elif ready is not None:
                    ready.append(fd)
            return self._rings != since or written
        finally:
            self._park.release()

    def _forget(self) -> None:
        # A forked child must not share its parent's doorbell, ring-stream slots or helper threads,
        # none of which runs in it. The child's copy of the eventfd is its own descriptor: closing
        # it here leaves the parent's open. The inherited lock is not taken: another thread may
        # have held it at the fork. The exit registration of stop() is inherited with its flag.
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        self._poller = None
        self._lock = threading.Lock()
        self._park = threading.Lock()
        self._deadlines = {}
        self._rings = 0
        self._armed = False
        self._helpers = {}
        self._slots = {}
        self._free_slots = []
        self._slots_made = 0
        self._unmarked = set()
        self._relay = None
        self._watched = set()


TRANSFER_PROGRESS = TransferProgress()
"""This process's doorbell for the executor's idle pacing."""

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=TRANSFER_PROGRESS._forget)
