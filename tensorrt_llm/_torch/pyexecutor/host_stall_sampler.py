# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python stack samples of the executor thread during a slow host critical window (diagnostic, default off).

The host phase timer (``host_phase_timer.py``) says WHICH loop phase of a slow iteration took the time; this says
WHERE in Python. When the critical window (previous GPU step done -> next graph launch) of an iteration has been open
longer than ``threshold_ms``, a daemon thread samples the executor thread's stack (``sys._current_frames``) every
``interval_ms`` until the launch. The samples, grouped by stack, are logged with the timer's slow-iteration line.
Below the threshold the sampler thread only waits on a condition: no sampling, no GIL traffic.

Environment (needs ``TLLM_HOST_PHASE_TIMING``):

* ``TLLM_HOST_STALL_SAMPLE_MS=<ms>``: open time after which to sample (0 or unset: off). Pick it below the GPU step
  time (e.g. 35 for a 52 ms step) so the part of the window that can make the GPU idle is sampled.
* ``TLLM_HOST_STALL_SAMPLE_INTERVAL_MS=<ms>``: sampling period (default 2).
* ``TLLM_HOST_STALL_SAMPLE_DEPTH=<n>``: frames kept per sample, innermost first (default 14).

A sample needs the GIL: a stall inside a native call that holds the GIL shows up as missing samples (fewer than the
open time / interval), which is itself the answer. Python's GIL switch interval bounds how late a sample can be.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

ENV_THRESHOLD = "TLLM_HOST_STALL_SAMPLE_MS"
ENV_INTERVAL = "TLLM_HOST_STALL_SAMPLE_INTERVAL_MS"
ENV_DEPTH = "TLLM_HOST_STALL_SAMPLE_DEPTH"
DEFAULT_INTERVAL_MS = 2.0
DEFAULT_DEPTH = 14


def summarize_frame(frame: Any, depth: int) -> str:
    """``file:line func`` of up to ``depth`` frames, innermost first, joined by `` < ``; paths shortened to the part
    after ``tensorrt_llm/`` (or the base name)."""
    parts: List[str] = []
    while frame is not None and len(parts) < depth:
        code = frame.f_code
        path = code.co_filename
        cut = path.rfind("tensorrt_llm/")
        short = path[cut + len("tensorrt_llm/") :] if cut >= 0 else os.path.basename(path)
        parts.append(f"{short}:{frame.f_lineno} {code.co_name}")
        frame = frame.f_back
    return " < ".join(parts)


class StallSampler:
    """Arm at the start of a critical window, disarm at its end; samples the armed thread once the window is older than
    the threshold. ``start_thread=False`` leaves sampling to explicit ``tick`` calls (tests)."""

    def __init__(
        self,
        threshold_ms: float,
        interval_ms: float = DEFAULT_INTERVAL_MS,
        depth: int = DEFAULT_DEPTH,
        clock: Callable[[], float] = time.monotonic,
        frames: Callable[[], Dict[int, Any]] = sys._current_frames,
        start_thread: bool = True,
    ) -> None:
        if threshold_ms <= 0 or interval_ms <= 0:
            raise ValueError("threshold_ms and interval_ms must be positive")
        self.threshold_s = threshold_ms / 1e3
        self.interval_s = interval_ms / 1e3
        self.depth = int(depth)
        self._clock = clock
        self._frames = frames
        self._cond = threading.Condition()
        self._armed_at: Optional[float] = None
        self._tid: Optional[int] = None
        self._samples: Counter = Counter()
        self._stop = False
        self._thread: Optional[threading.Thread] = None
        if start_thread:
            self._thread = threading.Thread(
                target=self._run, name="tllm-host-stall-sampler", daemon=True
            )
            self._thread.start()

    def arm(self, thread_id: Optional[int] = None) -> None:
        with self._cond:
            self._armed_at = self._clock()
            self._tid = threading.get_ident() if thread_id is None else thread_id
            self._samples = Counter()
            self._cond.notify()

    def disarm(self) -> Tuple[Counter, float]:
        """End the window: ``(samples by stack, seconds the window was open)``; empty when never armed."""
        with self._cond:
            opened = self._armed_at
            self._armed_at = None
            samples, self._samples = self._samples, Counter()
            return samples, (self._clock() - opened) if opened is not None else 0.0

    def tick(self) -> bool:
        """Take one sample if armed past the threshold; True if a sample was taken."""
        with self._cond:
            if self._armed_at is None or self._clock() - self._armed_at < self.threshold_s:
                return False
            tid = self._tid
        frame = self._frames().get(tid)
        if frame is None:
            return False
        stack = summarize_frame(frame, self.depth)
        del frame
        with self._cond:
            if self._armed_at is None:
                return False
            self._samples[stack] += 1
        return True

    def close(self, timeout: float = 1.0) -> None:
        """Stop the sampling thread and wait (at most ``timeout`` s) until it has exited."""
        with self._cond:
            self._stop = True
            self._cond.notify()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._stop and self._armed_at is None:
                    self._cond.wait()
                if self._stop:
                    return
                due = self._armed_at + self.threshold_s - self._clock()
                if due > 0:
                    self._cond.wait(timeout=due)
                    continue
            self.tick()
            time.sleep(self.interval_s)


def format_samples(
    samples: Counter, open_s: float, interval_s: float, threshold_s: float, top: int = 3
) -> str:
    total = sum(samples.values())
    expected = max(int((open_s - threshold_s) / interval_s), 0)
    head = f"{total} samples (about {expected} expected at {interval_s * 1e3:g} ms after {threshold_s * 1e3:g} ms)"
    tops = [f"[{n}x] {stack}" for stack, n in samples.most_common(top)]
    return head + ("; " + " | ".join(tops) if tops else "")


def from_env(environ=os.environ) -> Optional[StallSampler]:
    raw = (environ.get(ENV_THRESHOLD, "") or "").strip()
    if not raw or float(raw) <= 0:
        return None
    interval = float((environ.get(ENV_INTERVAL, "") or "").strip() or DEFAULT_INTERVAL_MS)
    depth = int((environ.get(ENV_DEPTH, "") or "").strip() or DEFAULT_DEPTH)
    return StallSampler(float(raw), interval_ms=interval, depth=depth)
