# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-0 idle wait of the executor while the cross-instance prefix pull is on.

The executor's rank 0 blocks on its request queue when it has no work. The prefix pull
(``prefix_pull.py``) receives PULL / reply messages on listener threads; they are only acted on
by an executor iteration, so a message that reaches a blocked rank 0 must wake it. Three parts:

* ``wake()`` (any thread) queues ONE wake token unless one is already queued. The token is a
  ``RequestQueueItem`` that every rank drops (a prefix-load completion naming no load). The flag
  replaces the earlier "skip when the queue is non-empty" check: the flag is cleared only when a
  fetch dequeues the token, so a wake never depends on which other items the queue holds.
* ``idle_timeout()`` (rank 0, at the idle decision): a pending inbox message means "do not
  block" (timeout 0); otherwise the wait is bounded by the heartbeat (<= 1 s) instead of forever,
  so any wake that is lost or never sent (a message on a path that does not call ``wake``)
  costs at most one heartbeat.
* counters, logged by the executor: a heartbeat timeout that finds inbox input is a RESCUE,
  i.e. evidence that a wake was lost; the soak gate requires it to stay 0.

Stdlib only (the executor imports it; the unit test loads it without torch).
"""

import datetime
import threading
import time
from typing import Any, Callable, List, Optional

HEARTBEAT_DEFAULT_S = 1.0
WAKE_TOKEN_TAG = "r1_wake"  # nosec B105 - a log tag, not a credential


class IdleWaker:
    """Wake token + bounded idle wait for one executor's rank 0 (see the module docstring).

    Args:
        request_queue: the executor request queue's ``queue.Queue``.
        enqueue_lock: the executor request queue's enqueue lock (tokens are queued under it,
            like every other item).
        make_token: builds one wake-token queue item.
        is_active: whether the request queue still accepts items (False after shutdown).
        pending_input: whether the prefix-pull inboxes hold messages no iteration drained yet.
        heartbeat_s: bound of the idle wait in seconds (0 = wait for an item, as stock).
    """

    def __init__(
        self,
        request_queue: Any,
        enqueue_lock: Any,
        make_token: Callable[[], Any],
        is_active: Callable[[], bool],
        pending_input: Callable[[], bool],
        heartbeat_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._rq = request_queue
        self._lock = enqueue_lock
        self._make_token = make_token
        self._is_active = is_active
        self._pending_input = pending_input
        self.heartbeat_s = float(heartbeat_s)
        self._clock = clock
        self._token_queued = False
        self._flag_lock = threading.Lock()
        self.n_wakes = 0  # tokens queued
        self.n_coalesced = 0  # wakes that found a token already queued
        self.n_wake_errors = 0
        self.n_flag_heals = 0  # flag set with no token queued (healed at an idle decision)
        self.n_idle_waits = 0  # idle decisions on rank 0
        self.n_pending_at_idle = 0  # idle decisions that found inbox input (did not block)
        self.n_hb_timeouts = 0  # heartbeat waits that returned no item
        self.n_rescued = 0  # heartbeat timeouts that found inbox input = a lost wake, rescued
        self.blocked_s = 0.0
        self._last_log = 0.0
        self._wait_kind: Optional[str] = None

    # -- any thread ---------------------------------------------------------------------------

    def wake(self) -> None:
        """Make the next (or current) idle wait of rank 0 return; never blocks for long."""
        try:
            if not self._is_active():
                return
            with self._lock:
                with self._flag_lock:
                    if self._token_queued:
                        self.n_coalesced += 1
                        return
                    self._token_queued = True
                self._rq.put(self._make_token())
                self.n_wakes += 1
        except Exception:  # counted; the heartbeat bounds what a failed wake costs
            self.n_wake_errors += 1

    # -- rank 0, executor thread --------------------------------------------------------------

    def idle_timeout(self, timeout: Optional[datetime.timedelta]) -> Optional[datetime.timedelta]:
        """The wait to use when rank 0 is idle; ``timeout`` is the stock one (None = forever)."""
        self.n_idle_waits += 1
        if self._token_queued:
            # A set flag must mean a queued token; heal it if the token left the queue some other
            # way (queued under the enqueue lock, so the check is consistent with wake()).
            with self._lock:
                with self._flag_lock:
                    if self._token_queued and self._rq.empty():
                        self._token_queued = False
                        self.n_flag_heals += 1
        if self._pending_input():
            self.n_pending_at_idle += 1
            self._wait_kind = "pending"
            return datetime.timedelta(0)
        if self.heartbeat_s > 0 and (timeout is None or timeout.total_seconds() > self.heartbeat_s):
            self._wait_kind = "hb"
            return datetime.timedelta(seconds=self.heartbeat_s)
        self._wait_kind = "stock"
        return timeout

    @staticmethod
    def is_token(item: Any) -> bool:
        return getattr(item, "control_id", None) == WAKE_TOKEN_TAG

    def after_fetch(self, items: List[Any], idle: bool, t_wait_s: float) -> None:
        """Account one fetch of rank 0: clear the flag when the token was dequeued."""
        if any(self.is_token(item) for item in items):
            with self._flag_lock:
                self._token_queued = False
        kind, self._wait_kind = self._wait_kind, None
        if not idle:
            return
        self.blocked_s += t_wait_s
        if not items and kind == "hb":
            self.n_hb_timeouts += 1
            # Input waited in the inbox through a whole heartbeat with no token queued for it: its
            # wake was lost (or never sent) and the heartbeat is what serves it.
            if self._pending_input() and not self._token_queued:
                self.n_rescued += 1

    def stats_line(self) -> str:
        return (
            f"R1 idle: waits {self.n_idle_waits} blocked_s {self.blocked_s:.1f} wakes {self.n_wakes} "
            f"coalesced {self.n_coalesced} wake_errors {self.n_wake_errors} flag_heals "
            f"{self.n_flag_heals} pending_at_idle "
            f"{self.n_pending_at_idle} hb_s {self.heartbeat_s:g} hb_timeouts {self.n_hb_timeouts} "
            f"rescued {self.n_rescued}"
        )

    def maybe_log(self, log_fn: Callable[[str], None], period_s: float = 60.0) -> None:
        now = self._clock()
        if now - self._last_log >= period_s:
            self._last_log = now
            log_fn(self.stats_line())
