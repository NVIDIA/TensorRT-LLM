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
"""Bounded wait before scheduling a pass that would carry little new work.

A DWDP context pass pays a fixed weight-pull floor (~0.5 s) however few tokens it carries. With the overlap
executor the next pass is scheduled while the previous one still runs on the GPU, so waiting a little before
scheduling costs no GPU time as long as that forward is still running. During the wait the executor collects
finished prefix loads and fetches newly arrived requests, so they join this pass instead of the next one.

Off unless TRTLLM_DWDP_MIN_BATCH_WAIT=1. The wait never starts when no work is expected (no prefix load in
flight and no request queued) and stops as soon as the ready work reaches the threshold, the time bound is
reached, nothing more is expected, or the forward in flight has finished (the GPU would idle).
"""

import os
import time
from collections import Counter
from typing import Callable, Optional

__all__ = ["MinBatchWaiter", "min_batch_waiter_from_env"]

ENABLE_ENV = "TRTLLM_DWDP_MIN_BATCH_WAIT"
TOKENS_ENV = "TRTLLM_DWDP_MIN_BATCH_TOKENS"
WAIT_MS_ENV = "TRTLLM_DWDP_MIN_BATCH_WAIT_MS"
POLL_MS_ENV = "TRTLLM_DWDP_MIN_BATCH_POLL_MS"
#: TRTLLM_DWDP_MIN_BATCH_IDLE_MS (default 0 = as before): how long the wait may go on once the previous forward has
#: finished (the GPU idles). A DWDP pass pays its weight pull (~0.5 s on DWDP4, ~0.9 s on DWDP8/16) however few tokens
#: it carries, so idling briefly for landings about to finish beats a pass of a few K tokens. Keep it below half the
#: pull floor.
IDLE_MS_ENV = "TRTLLM_DWDP_MIN_BATCH_IDLE_MS"
#: Seconds between the counter reports.
REPORT_INTERVAL = 30.0


class MinBatchWaiter:
    """Decides whether and how long to wait before scheduling, and counts what the waits bought."""

    def __init__(
        self,
        min_tokens: int = 6144,
        max_wait_s: float = 0.2,
        max_idle_s: float = 0.0,
        poll_s: float = 0.005,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.min_tokens = int(min_tokens)
        self.max_wait_s = float(max_wait_s)
        self.max_idle_s = float(max_idle_s)
        self.poll_s = float(poll_s)
        self._clock = clock
        self._sleep = sleep
        self._forward_event = None
        self.stats = Counter()
        self._since = clock()

    def record_forward(self, stream=None) -> None:
        """Mark the end of the forward just enqueued, so a wait can stop when the GPU finishes it."""
        import torch

        if not torch.cuda.is_available():
            return
        event = torch.cuda.Event()
        event.record(stream)
        self._forward_event = event

    def gpu_busy(self) -> bool:
        """Whether the last recorded forward is still running (no recorded forward: not busy)."""
        event = self._forward_event
        return event is not None and not event.query()

    def run(
        self,
        ready_tokens: Callable[[], int],
        work_expected: Callable[[], bool],
        refresh: Callable[[], None],
        gpu_busy: Optional[Callable[[], bool]] = None,
    ) -> str:
        """Wait (bounded) for the schedulable work to reach `min_tokens`; returns why it stopped.

        Args:
            ready_tokens: New context tokens the scheduler could put in the pass now.
            work_expected: Whether more work can show up soon (prefix loads in flight, requests queued).
            refresh: Collects finished loads and fetches new requests (called between polls).
            gpu_busy: Whether the previous forward is still running; defaults to the recorded event.
        """
        busy = gpu_busy or self.gpu_busy
        self.stats["checks"] += 1
        ready = ready_tokens()
        if ready >= self.min_tokens:
            reason = "full"
        elif not work_expected():
            reason = "nothing_expected"
        elif not busy() and self.max_idle_s <= 0:
            reason = "gpu_idle"
        else:
            reason = None
        if reason is not None:
            self.stats[f"skip_{reason}"] += 1
            self._report()
            return f"skip_{reason}"
        start = self._clock()
        before = ready
        reason = "max_wait"
        idle_since = None if busy() else start
        while self._clock() - start < self.max_wait_s:
            self._sleep(self.poll_s)
            refresh()
            ready = ready_tokens()
            if ready >= self.min_tokens:
                reason = "full"
                break
            if not busy():
                # past the forward's end: go on only within the idle bound (default 0: stop at once, as before)
                now = self._clock()
                idle_since = now if idle_since is None else idle_since
                if now - idle_since >= self.max_idle_s:
                    reason = "gpu_idle"
                    break
            if not work_expected():
                reason = "nothing_expected"
                break
        waited = self._clock() - start
        self.stats["waits"] += 1
        self.stats[f"stop_{reason}"] += 1
        self.stats["waited_ms"] += int(round(waited * 1000))
        self.stats["tokens_gained"] += max(0, ready - before)
        self._report()
        return reason

    def _report(self) -> Optional[str]:
        now = self._clock()
        if now - self._since < REPORT_INTERVAL:
            return None
        s = self.stats
        report = (
            f"min-batch wait: {s['checks']} checks, {s['waits']} waits ({s['waited_ms']} ms, "
            f"+{s['tokens_gained']} tokens; stops full {s['stop_full']} / max {s['stop_max_wait']} / "
            f"gpu idle {s['stop_gpu_idle']} / nothing expected {s['stop_nothing_expected']}); skipped: full "
            f"{s['skip_full']}, nothing expected {s['skip_nothing_expected']}, gpu idle {s['skip_gpu_idle']}"
        )
        try:
            from tensorrt_llm.logger import logger

            logger.info(report)
        except Exception:  # noqa: BLE001 - reporting must not fail the executor loop
            pass
        self.stats = Counter()
        self._since = now
        return report


def min_batch_waiter_from_env() -> Optional[MinBatchWaiter]:
    """A waiter configured from the environment, or None when the wait is off."""
    if os.environ.get(ENABLE_ENV, "0") != "1":
        return None
    return MinBatchWaiter(
        min_tokens=int(os.environ.get(TOKENS_ENV, "6144")),
        max_wait_s=float(os.environ.get(WAIT_MS_ENV, "200")) / 1000.0,
        max_idle_s=float(os.environ.get(IDLE_MS_ENV, "0")) / 1000.0,
        poll_s=float(os.environ.get(POLL_MS_ENV, "5")) / 1000.0,
    )
