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
"""Opt-in store-tier admission gate: a waiting first context chunk is admitted after its store pages
landed on the host tier, so a forward does not wait on store reads that a burst of resumed
conversations queued ahead of it.

With the Mooncake store tier (``store_tier``) a resumed conversation whose prefix sits in the store
is prefetched to the host tier while it waits (``select_store_prefetch``). The store IO is
stream-ordered: a forward that onboards a page still in flight waits on the GPU for the store read,
and with a pipeline-parallel context server every stage waits with it. When many resumed
conversations arrive at once, the prefetch reads queue up, and the shortest-uncached-first order of
the PP stage agreement admits exactly the resumed chunks (deep prefix, short suffix) whose reads are
still queued, while chunks that need no store read wait behind them.

The gate keeps that order from blocking the pipeline, on the first PP rank only (the rank that
schedules; the others adopt its schedule):

* Each prefetch call is bracketed by the store level's enqueued-read page counter
  (``promoted_pages``). A request whose prefetch enqueued store reads is *pending* until the IO's
  completed-read row counter (``get_rows``, one row per page) reaches the counter value after its
  prefetch. Reads complete roughly in submission order, so this is an estimate; the guards below
  bound what a wrong estimate costs.
* The stage agreement reserves pending requests after the others (``deprioritize``), and the
  scheduler pass leaves out the pending ones (``hold``).
* Guards: a request is held at most ``max_hold_s`` in total, counted from the first time its
  prefetch enqueued reads (a later reservation's prefetch does not restart the clock); nothing is
  held while the store has no read outstanding, and when every store op finished the counters are
  re-based, so reads the IO finished without counting them cannot keep a request pending; and when
  every first chunk the pass could admit is held and no started prompt can run a chunk in it, the
  one whose reads were enqueued first is released, so the gate never idles the context server on
  its own.

The gate only reorders admission. Every forward still waits for the real completion events of the
pages it reads, so correctness never depends on the estimate.

Knobs (environment, read on every context rank; the gate itself runs on the first PP rank):

* ``TLLM_KV_STORE_TIER_ADMIT_RESIDENT``: ``1`` turns the gate on; unset, empty or ``0`` leaves it
  off.
* ``TLLM_KV_STORE_TIER_ADMIT_MAX_HOLD_S``: the longest a request is held, seconds (default 20).
* ``TLLM_KV_STORE_TIER_ADMIT_PROBE_REQS``: with the gate on, the most waiting first chunks prefetched
  per pass (default 64); the larger of it and ``kv_cache_config.disk_prefetch_num_reqs`` applies on
  every rank, so the gate knows which waiting chunks need store reads.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Optional

ENABLE_ENV = "TLLM_KV_STORE_TIER_ADMIT_RESIDENT"
MAX_HOLD_S_ENV = "TLLM_KV_STORE_TIER_ADMIT_MAX_HOLD_S"
PROBE_REQS_ENV = "TLLM_KV_STORE_TIER_ADMIT_PROBE_REQS"

DEFAULT_MAX_HOLD_S = 20.0
DEFAULT_PROBE_REQS = 64
LOG_INTERVAL_S = 60.0
LOG_PREFIX = "[store_admit]"


def gate_requested(env: Mapping[str, str] = os.environ) -> bool:
    """Whether ``TLLM_KV_STORE_TIER_ADMIT_RESIDENT`` turns the gate on.

    Raises:
        ValueError: A value other than ``1``, empty or ``0``.
    """
    text = env.get(ENABLE_ENV, "").strip()
    if text in ("", "0"):
        return False
    if text == "1":
        return True
    raise ValueError(f"{LOG_PREFIX} {ENABLE_ENV}={text!r}: use 1 to turn the gate on, or unset it")


def _positive_float(env: Mapping[str, str], name: str, default: float) -> float:
    text = env.get(name, "").strip()
    if not text:
        return default
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(f"{LOG_PREFIX} {name}={text!r} is not a number") from error
    if not value > 0:  # also refuses NaN
        raise ValueError(f"{LOG_PREFIX} {name}={text!r} must be positive")
    return value


def _positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    text = env.get(name, "").strip()
    if not text:
        return default
    try:
        value = int(text)
    except ValueError as error:
        raise ValueError(f"{LOG_PREFIX} {name}={text!r} is not an integer") from error
    if value < 1:
        raise ValueError(f"{LOG_PREFIX} {name}={text!r} must be at least 1")
    return value


@dataclass
class _Pending:
    """A request whose prefetch enqueued store reads: the read counter value they complete at, and
    when its hold clock started."""

    watermark: int
    since: float


class StoreAdmitGate:
    """First-rank bookkeeping of the store reads each waiting first chunk still waits for.

    Args:
        max_hold_s: the longest a request is held, seconds.
        probe_reqs: the most waiting first chunks prefetched per pass while the gate is on.
    """

    def __init__(
        self, max_hold_s: float = DEFAULT_MAX_HOLD_S, probe_reqs: int = DEFAULT_PROBE_REQS
    ):
        if not max_hold_s > 0:
            raise ValueError(f"max_hold_s {max_hold_s} must be positive")
        if probe_reqs < 1:
            raise ValueError(f"probe_reqs {probe_reqs} must be at least 1")
        self.max_hold_s = max_hold_s
        self.probe_reqs = probe_reqs
        self._pending: dict[int, _Pending] = {}
        # Per waiting first chunk whose prefetch ever enqueued reads: when its hold clock started.
        # Kept until the request is no longer a waiting first chunk, so the hold is bounded in
        # total, not per prefetch.
        self._hold_start: dict[int, float] = {}
        # Latest store counters: reads enqueued (pages) and completed (rows, one per page), and the
        # largest surplus of completed over enqueued seen (reads the IO counted that no migration
        # enqueued, e.g. a bring-up self-test), which offsets the completed counter.
        self._enqueued = 0
        self._completed = 0
        self._offset = 0
        self._last_log: Optional[float] = None
        # Counters for the stats line.
        self.num_noted = 0
        self.num_landed = 0
        self.num_timed_out = 0
        self.num_idle_released = 0
        self.num_work_released = 0
        self.num_held_passes = 0
        self.max_held = 0
        self.held_now = 0

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Optional["StoreAdmitGate"]:
        """The gate the knobs ask for, or None when it is off.

        Raises:
            ValueError: A malformed knob.
        """
        if not gate_requested(env):
            return None
        return cls(
            max_hold_s=_positive_float(env, MAX_HOLD_S_ENV, DEFAULT_MAX_HOLD_S),
            probe_reqs=_positive_int(env, PROBE_REQS_ENV, DEFAULT_PROBE_REQS),
        )

    def observe(self, enqueued: int, completed: int, io_idle: bool = False) -> None:
        """Records the store level's read counters (``promoted_pages``, ``get_rows``).

        ``io_idle``: every store op enqueued so far has finished. The completed counter is then
        re-based onto the enqueued one, so rows the IO finished without counting them (a failed
        read under a fault mode that does not abort) cannot leave reads outstanding for good.
        """
        self._enqueued = enqueued
        self._completed = completed
        if io_idle:
            self._offset = completed - enqueued
        else:
            self._offset = max(self._offset, completed - enqueued)

    def _completed_reads(self) -> int:
        return self._completed - self._offset

    @property
    def outstanding(self) -> int:
        """Store reads enqueued but not completed (pages), by the latest counters."""
        return max(self._enqueued - self._completed_reads(), 0)

    def note_prefetch(
        self, request_id: int, enqueued_before: int, enqueued_after: int, now: float
    ) -> None:
        """Records one request's prefetch: the read counter before and after its prefetch call.

        A prefetch that enqueued no store read leaves the request admissible; one that did makes it
        pending until the completed reads reach ``enqueued_after``. A request prefetched again (a
        new stage-agreement reservation) keeps its first hold start, also after it timed out or
        was let through; once ``max_hold_s`` has passed since then it is not held again.
        """
        self.num_noted += 1
        if enqueued_after <= enqueued_before:
            return
        since = self._hold_start.setdefault(request_id, now)
        if now - since >= self.max_hold_s:
            self._pending.pop(request_id, None)
            return
        self._pending[request_id] = _Pending(watermark=enqueued_after, since=since)

    def discard(self, request_id: int) -> None:
        """Forgets a request (it ended or was admitted)."""
        self._pending.pop(request_id, None)
        self._hold_start.pop(request_id, None)

    def is_pending(self, request_id: int) -> bool:
        """Whether a request still waits for store reads by the latest counters (no timeouts here;
        ``hold`` applies them). Used to order the stage agreement's reservations."""
        pending = self._pending.get(request_id)
        if pending is None or self.outstanding == 0:
            return False
        return self._completed_reads() < pending.watermark

    def hold(
        self,
        waiting_first: Iterable[int],
        held_elsewhere: frozenset,
        has_started_prompt: bool,
        now: float,
    ) -> frozenset:
        """The waiting first chunks this scheduler pass leaves out.

        Args:
            waiting_first: the waiting first chunks' request ids, oldest first.
            held_elsewhere: ids the pass already leaves out for other reasons (stage agreement,
                admission back-pressure); they are not candidates here.
            has_started_prompt: whether a started prompt can run a chunk in this pass (one whose
                previous chunk is still in an in-flight micro-batch cannot).
            now: ``time.monotonic()``.

        Returns:
            The ids to leave out of this pass.
        """
        waiting = list(waiting_first)
        live = set(waiting)
        for request_id in [r for r in self._pending if r not in live]:
            # Admitted (no longer a waiting first chunk) or ended.
            del self._pending[request_id]
        for request_id in [r for r in self._hold_start if r not in live]:
            del self._hold_start[request_id]
        if self.outstanding == 0:
            if self._pending:
                self.num_idle_released += len(self._pending)
                self._pending.clear()
            self.held_now = 0
            return frozenset()
        completed = self._completed_reads()
        held: list[int] = []
        candidates = 0
        for request_id in waiting:
            if request_id in held_elsewhere:
                continue
            candidates += 1
            pending = self._pending.get(request_id)
            if pending is None:
                continue
            if completed >= pending.watermark:
                self.num_landed += 1
                del self._pending[request_id]
            elif now - pending.since >= self.max_hold_s:
                self.num_timed_out += 1
                del self._pending[request_id]
            else:
                held.append(request_id)
        if held and not has_started_prompt and len(held) == candidates:
            # Nothing else would run: let the one whose reads were enqueued first through.
            first = min(held, key=lambda r: self._pending[r].watermark)
            held.remove(first)
            del self._pending[first]
            self.num_work_released += 1
        self.held_now = len(held)
        if held:
            self.num_held_passes += 1
            self.max_held = max(self.max_held, len(held))
        return frozenset(held)

    def summary(self) -> str:
        """One stats line."""
        return (
            f"{LOG_PREFIX} held_now={self.held_now} max_held={self.max_held} "
            f"pending={len(self._pending)} held_passes={self.num_held_passes} "
            f"noted={self.num_noted} landed={self.num_landed} timed_out={self.num_timed_out} "
            f"idle_released={self.num_idle_released} work_released={self.num_work_released} "
            f"outstanding_pages={self.outstanding} max_hold_s={self.max_hold_s:g} "
            f"probe_reqs={self.probe_reqs}"
        )

    def maybe_summary(self, now: float, force: bool = False) -> Optional[str]:
        """The stats line every ``LOG_INTERVAL_S`` (``now`` from ``time.monotonic()``), else None."""
        if self._last_log is None:
            self._last_log = now
            if not force:
                return None
        if not force and now - self._last_log < LOG_INTERVAL_S:
            return None
        self._last_log = now
        return self.summary()
