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
"""One background thread that runs KV cache manager work beside the executor thread.

The executor thread opens two kinds of windows in which the helper may start an item:

* ``forward``: the executor is inside the forward call of a batch that captures no CUDA graph
  (a context-only batch outside warmup). Releases start at any time in it; prefetches start
  only during the first ``forward_start_fraction`` of the forward's running average length, so
  they do not contend with the scheduling pass that follows for the manager's lock.
* ``wait``: the executor waits for the previous step's sampler event. Releases only.

An item that started in a window may outlive it. :meth:`begin_forward` of a batch that may capture
a CUDA graph waits for it, so no helper call is ever made during a capture. The helper is idle
outside the windows. :meth:`drain` runs the queued releases on the calling thread.

KVCacheManagerV2 serializes its own state with an API lock and supports building a cache on one
thread and handing it to another (``cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/AGENTS.md``,
"Using KVCM2 from more than one thread"). The helper consumes deferred closes and queues
prefetch refunds. The executor owns the request map and applies those refunds.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Optional

from tensorrt_llm.logger import logger

# Item kinds, in the order the helper takes them.
RELEASE = 0
PREFETCH = 1
_KIND_NAMES = ("release", "prefetch")


class KvHostHelper:
    """A FIFO per item kind, run by one daemon thread inside executor-defined windows."""

    def __init__(
        self,
        device: Optional[int],
        *,
        name: str = "kv-host-helper",
        forward_start_fraction: float = 0.7,
        start_thread: bool = True,
    ) -> None:
        self._device = device
        self._name = name
        self._forward_start_fraction = forward_start_fraction
        self._cond = threading.Condition()
        # Claim and retire work under the queue condition. A caller draining
        # releases must not wait for an unrelated, potentially slow remote read.
        self._running: int | None = None
        self._hold_prefetch = False
        self._queues: tuple[deque, deque] = (deque(), deque())
        self._in_forward = False
        self._in_wait = False
        self._forward_started = 0.0
        self._forward_ema: Optional[float] = None
        self._stopped = False
        self._error: Optional[BaseException] = None
        self.num_run = [0, 0]
        self.num_forward_waits = 0
        self._thread: Optional[threading.Thread] = None
        self._startup_error: Optional[BaseException] = None
        if start_thread:
            started = threading.Event()
            self._thread = threading.Thread(
                target=self._run, args=(started,), name=name, daemon=True
            )
            self._thread.start()
            # The thread reports its setup before the helper is handed out: a helper whose thread
            # exited would accept work that never runs.
            started.wait()
            if self._startup_error is not None:
                self._thread.join()
                raise RuntimeError(
                    f"{name} could not start: {self._startup_error!r}"
                ) from self._startup_error

    # ---- executor thread --------------------------------------------------------------------

    def submit(self, kind: int, item: Callable[[], None]) -> None:
        """Queue ``item``; it runs on the helper thread in a window that allows ``kind``."""
        with self._cond:
            self._raise_pending_error_locked()
            if self._stopped:
                raise RuntimeError(f"{self._name} is stopped")
            self._queues[kind].append(item)
            self._cond.notify()

    def withdraw(self, kind: int, item: Callable[[], None]) -> bool:
        """Take a queued ``item`` of ``kind`` off its queue; False if it is not queued (it has
        started, or was dropped). A cancelled item is withdrawn so that the queue holds live work
        only: what it holds stays within the caller's own bound."""
        with self._cond:
            try:
                self._queues[kind].remove(item)
            except ValueError:
                return False
            return True

    def num_pending(self, kind: int) -> int:
        return len(self._queues[kind])

    def begin_forward(self, may_capture: bool, *, generation: bool = False) -> None:
        """Ordinary decode closes the window. Only capture needs a quiescent helper."""
        with self._cond:
            self._in_wait = False
            self._in_forward = not (may_capture or generation)
            if self._in_forward:
                self._forward_started = time.monotonic()
                self._cond.notify()
            elif may_capture and self._running is not None:
                self.num_forward_waits += 1
                self._cond.wait_for(lambda: self._running is None)
        self.raise_pending_error()

    def end_forward(self) -> None:
        with self._cond:
            if self._in_forward:
                elapsed = time.monotonic() - self._forward_started
                ema = self._forward_ema
                self._forward_ema = elapsed if ema is None else 0.8 * ema + 0.2 * elapsed
            self._in_forward = False

    def begin_wait(self) -> None:
        """The executor starts waiting for the previous step's GPU work."""
        with self._cond:
            self._in_wait = True
            self._cond.notify()

    def end_wait(self) -> None:
        with self._cond:
            self._in_wait = False

    def in_window(self, kind: int) -> bool:
        """Whether the executor is in a window that allows ``kind`` right now. An item that ends
        outside one ran past the window it started in, into what the executor did after it."""
        with self._cond:
            return self._allowed(kind)

    def hold_running_prefetch(self) -> bool:
        """Keep new reads out until a capacity probe observes the end of this read."""
        with self._cond:
            # The scheduler can only record a retry if this call returns.
            self._raise_pending_error_locked()
            self._hold_prefetch = self._running == PREFETCH
            return self._hold_prefetch

    def wait_for_running(self, kind: int) -> None:
        """Wait for the current item only. Keep queued work for the next window."""
        with self._cond:
            if self._running == kind:
                completed = self.num_run[kind]
                self._cond.wait_for(lambda: self.num_run[kind] != completed)
        self.raise_pending_error()

    def drain(self, kind: int, run_inline: Callable[[], None]) -> None:
        """Finish work of one kind. Only the executor can enqueue more work."""
        with self._cond:
            self._queues[kind].clear()
            if self._running == kind:
                self._cond.wait_for(lambda: self._running != kind)
        run_inline()
        self.raise_pending_error()

    def quiesce(self) -> None:
        """Withdraw all queued work and wait for both kinds before bulk cleanup.

        The executor owns the deferred handles and reservations. It must settle
        them before consuming any error from the worker.
        """
        with self._cond:
            for queue in self._queues:
                queue.clear()
            self._cond.wait_for(lambda: self._running is None)

    def raise_pending_error(self) -> None:
        """Re-raise, on the executor thread, the first error an item raised on the helper."""
        with self._cond:
            self._raise_pending_error_locked()

    def _raise_pending_error_locked(self) -> None:
        if self._error is not None:
            error, self._error = self._error, None
            raise error

    def stop(self) -> None:
        """Stop the thread after its running item. Queued items are dropped."""
        with self._cond:
            self._stopped = True
            for queue in self._queues:
                queue.clear()
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    # ---- helper thread ----------------------------------------------------------------------

    def _allowed(self, kind: int) -> bool:
        if kind == RELEASE:
            return self._in_forward or self._in_wait
        if not self._in_forward or self._hold_prefetch:
            return False
        ema = self._forward_ema
        if ema is None:
            return True
        return time.monotonic() - self._forward_started < self._forward_start_fraction * ema

    def _next(self) -> Optional[tuple[int, Callable[[], None]]]:
        """The next item a window allows, or None. Called with the condition held."""
        for kind, queue in enumerate(self._queues):
            if queue and self._allowed(kind):
                return kind, queue.popleft()
        return None

    def run_one(self) -> bool:
        """Run one allowed item on the calling thread; False when there was none. The helper's
        loop step, also called by tests to drive the helper without a thread."""
        with self._cond:
            if self._running is not None:
                return False
            picked = self._next()
            if picked is None:
                return False
            kind, item = picked
            self._running = kind
        try:
            item()
        except BaseException as error:  # noqa: BLE001 - handed to the executor thread
            with self._cond:
                if self._error is None:
                    self._error = error
            logger.warning(f"{self._name}: a {_KIND_NAMES[kind]} item failed: {error!r}")
        finally:
            with self._cond:
                self.num_run[kind] += 1
                self._running = None
                self._cond.notify_all()
        return True

    def _run(self, started: Optional[threading.Event] = None) -> None:
        try:
            if self._device is not None:
                import torch

                torch.cuda.set_device(self._device)
        except BaseException as error:  # noqa: BLE001 - reported to the constructor
            self._startup_error = error
            with self._cond:
                self._stopped = True
            return
        finally:
            if started is not None:
                started.set()
        while True:
            with self._cond:
                while not self._stopped and not any(
                    queue and self._allowed(kind) for kind, queue in enumerate(self._queues)
                ):
                    # Only a notification makes an item allowed: submit, begin_forward and
                    # begin_wait notify; the end of a window or of its start fraction only
                    # disallows.
                    self._cond.wait()
                if self._stopped:
                    return
            self.run_one()
