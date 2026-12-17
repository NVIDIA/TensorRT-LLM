# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recycled CUDA events for the executor's per-step host paths.

A ``torch.cuda.Event`` made per step is destroyed (``cudaEventDestroy``) on
whichever thread drops its last reference, which for the sampler, the KV cache
manager and the drafter is the executor thread. ``cudaEventDestroy`` takes the
CUDA driver lock; on a disaggregated context worker the KV bounce threads hold
that lock for about a millisecond per ``cudaMemcpyBatchAsync``, so each destroy
on the executor thread costs 1.5-6 ms there instead of about 0.1 ms, right
before the next step's launch.

``pooled_event()`` returns a ``torch.cuda.Event`` whose CUDA event comes from a
process-wide free list. When the returned object is dropped, its CUDA event goes
back to the list instead of being destroyed, so in steady state no
``cudaEventCreate`` or ``cudaEventDestroy`` runs at all. Recycling is exact:

* The CUDA event is reissued only after the last Python reference to the event
  object is gone, so no holder can query, synchronize or wait on it again.
* Re-recording an event whose earlier record is still pending is legal CUDA. A
  ``cudaStreamWaitEvent`` already enqueued on it keeps the dependency it
  captured at enqueue time.
* An event acquired while the current stream is capturing a CUDA graph is a
  plain event, never a pooled one, so no pooled event becomes a graph node.

The caller must not hand the raw handle (``cuda_event``) to code that keeps it
past the event object's lifetime; every call site converted to this helper
passes the event object itself.
"""

import collections
import os
import threading
from typing import Deque, Dict, Optional

import torch

from tensorrt_llm.logger import logger

# Free events kept per device. Steady state holds the peak number of live
# per-step events (tens); the cap only bounds a pathological burst.
MAX_CACHED_PER_DEVICE = 1024


class _EventFreeList:
    """Per-device FIFO of idle default-flag CUDA events (never-recorded ones too)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._free: Dict[int, Deque[torch.cuda.Event]] = {}
        self.created = 0
        self.reused = 0
        self.returned = 0
        self.dropped = 0

    def take(self, device: int) -> torch.cuda.Event:
        with self._lock:
            free = self._free.get(device)
            if free:
                self.reused += 1
                event = free.popleft()
            else:
                self.created += 1
                event = None
        if event is not None:
            return event
        # Created lazily by torch on the first record, on the recording stream's device.
        return torch.cuda.Event()

    def give(self, device: int, event: torch.cuda.Event) -> None:
        with self._lock:
            free = self._free.setdefault(device, collections.deque())
            if len(free) < MAX_CACHED_PER_DEVICE:
                free.append(event)
                self.returned += 1
                return
            self.dropped += 1
        # Over the cap: let this one be destroyed normally (outside the lock).

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return dict(
                created=self.created,
                reused=self.reused,
                returned=self.returned,
                dropped=self.dropped,
                cached=sum(len(f) for f in self._free.values()),
            )

    def clear(self) -> None:
        with self._lock:
            self._free.clear()


_FREE_LIST = _EventFreeList()
# The event class the pool recycles. When ``torch.cuda.Event`` has been replaced
# (a test double), ``pooled_event`` defers to the replacement.
_TORCH_EVENT = torch.cuda.Event


class PooledCudaEvent(torch.cuda.Event):
    """A ``torch.cuda.Event`` backed by a recycled CUDA event.

    Every event operation goes to the recycled inner event; the base object is
    never recorded, so it never creates (or destroys) a CUDA event of its own.
    """

    def __new__(cls, inner: torch.cuda.Event, device: int):
        self = super().__new__(cls)
        self._inner = inner
        self._pool_device = device
        return self

    def __init__(self, *args, **kwargs) -> None:
        # State is set in __new__; the base takes no constructor arguments.
        pass

    @staticmethod
    def _unwrap(event):
        return event._inner if isinstance(event, PooledCudaEvent) else event

    def record(self, stream: Optional[torch.cuda.Stream] = None) -> None:
        self._inner.record(stream)

    def wait(self, stream: Optional[torch.cuda.Stream] = None) -> None:
        self._inner.wait(stream)

    def query(self) -> bool:
        return self._inner.query()

    def synchronize(self) -> None:
        self._inner.synchronize()

    def elapsed_time(self, end_event) -> float:
        return self._inner.elapsed_time(self._unwrap(end_event))

    def ipc_handle(self):
        raise RuntimeError("a pooled CUDA event is not interprocess")

    @property
    def cuda_event(self):
        return self._inner.cuda_event

    @property
    def event_id(self):
        return self._inner.event_id

    @property
    def device(self):
        return self._inner.device

    @property
    def _as_parameter_(self):
        return self._inner._as_parameter_

    def __repr__(self) -> str:
        return f"<PooledCudaEvent {self._inner!r}>"

    def __del__(self) -> None:
        inner = self.__dict__.pop("_inner", None)
        if inner is None:
            return
        try:
            device = self._pool_device
            if inner.device is not None and inner.device.index is not None:
                device = inner.device.index
            _FREE_LIST.give(device, inner)
        except Exception:  # interpreter teardown: let the event be destroyed normally
            pass


_BYPASS_LOGGED = False


def _log_bypass_once(reason: str) -> None:
    """Log once per process that ``pooled_event`` hands out plain events."""
    global _BYPASS_LOGGED
    if _BYPASS_LOGGED:
        return
    _BYPASS_LOGGED = True
    logger.info("CTX event pool bypassed: pid=%d reason=%s" % (os.getpid(), reason))


def pooled_event(device: Optional[int] = None) -> torch.cuda.Event:
    """A default-flag (untimed, non-blocking) CUDA event for a per-step path.

    Same semantics as ``torch.cuda.Event()``; see the module docstring. The
    event comes from the free list of ``device`` (default: the current device)
    and must be recorded on a stream of that device.
    """
    if torch.cuda.Event is not _TORCH_EVENT:
        _log_bypass_once("torch.cuda.Event is replaced")
        return torch.cuda.Event()
    if torch.cuda.is_current_stream_capturing():
        return torch.cuda.Event()
    if device is None:
        device = torch.cuda.current_device()
    return PooledCudaEvent(_FREE_LIST.take(device), device)


def wait_stream(waiter: torch.cuda.Stream, producer: torch.cuda.Stream) -> None:
    """``waiter.wait_stream(producer)`` through a recycled event.

    ``torch.cuda.Stream.wait_stream`` records a fresh ``torch.cuda.Event`` on
    ``producer`` and makes ``waiter`` wait for it; the event is created and
    destroyed on the calling thread in every call. This records a pooled event
    at the same point instead, which orders ``waiter`` identically.

    Streams of two devices, or objects that are not ``torch.cuda.Stream``s, go
    through ``waiter.wait_stream(producer)`` unchanged.
    """
    if (
        torch.cuda.Event is not _TORCH_EVENT
        or not isinstance(waiter, torch.cuda.Stream)
        or not isinstance(producer, torch.cuda.Stream)
        or waiter.device != producer.device
        or torch.cuda.is_current_stream_capturing()
    ):
        waiter.wait_stream(producer)
        return
    event = pooled_event(producer.device.index)
    event.record(producer)
    waiter.wait_event(event)


def event_pool_stats() -> Dict[str, int]:
    """Counters of the process-wide free list (for tests and logs)."""
    return _FREE_LIST.stats()


def _reset_event_pool_for_tests() -> None:
    global _BYPASS_LOGGED
    _BYPASS_LOGGED = False
    _FREE_LIST.clear()
    _FREE_LIST.created = _FREE_LIST.reused = 0
    _FREE_LIST.returned = _FREE_LIST.dropped = 0
