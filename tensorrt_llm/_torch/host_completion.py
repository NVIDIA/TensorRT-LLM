# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA events and stream fences that a host thread waits on.

A default CUDA event makes ``Event.synchronize()`` spin the calling CPU thread
until the GPU work completes, and ``Stream.synchronize()`` spins the same way.
A blocking event (``cudaEventBlockingSync``) puts the thread to sleep in the
driver until the work completes instead. Only the host wait changes: recording,
``query()``, ``Stream.wait_event()`` and timing behave the same.

Each host wait that goes through this module names the kind of wait it
serves:

``"result"``
    The executor waits for a step's results, such as sampled tokens copied to
    the host. The wait usually spans the forward pass.
``"background"``
    A helper thread waits off the executor loop, such as a connector's save or
    load handoff or the sampler's asynchronous copy worker.
``"fence"``
    The executor waits on a short ordering fence that has usually completed by
    the time it is checked, such as the input-copy fence or a timing event that
    is read after the step.

``TLLM_HOST_COMPLETION_EVENTS`` selects which kinds block, once per process:

``auto`` (default)
    ``result`` and ``background`` waits block. ``fence`` waits spin, because
    a driver wake can take longer than a short spin. ``result`` waits also spin
    where the executor thread runs on cores of its own
    (:func:`set_executor_thread_pinned`): no other thread of the process may
    use those cores or their SMT siblings, whoever pinned the thread, so a
    sleeping wait there frees no CPU time for the process.
``0``
    No kind blocks: every event is a default ``torch.cuda.Event``, and
    :func:`synchronize_stream` calls ``Stream.synchronize()``.
"""

import functools
import os
import threading
from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal, get_args

import torch

from tensorrt_llm.logger import logger

HostCompletionKind = Literal["result", "background", "fence"]
HOST_COMPLETION_KINDS: tuple[HostCompletionKind, ...] = get_args(HostCompletionKind)
_MODES = {
    "auto": frozenset({"result", "background"}),
    "0": frozenset(),
}

_tail_events = threading.local()
# Whether the executor thread runs on cores of its own (set_executor_thread_pinned).
_executor_thread_pinned = False


@functools.cache
def host_completion_policy() -> Mapping[str, bool]:
    """Return whether each kind's host waits block in the mode ``TLLM_HOST_COMPLETION_EVENTS`` selects."""
    value = os.environ.get("TLLM_HOST_COMPLETION_EVENTS", "auto")
    blocking = _MODES.get(value)
    if blocking is None:
        raise ValueError(
            f"TLLM_HOST_COMPLETION_EVENTS must be one of {', '.join(_MODES)}, got {value!r}"
        )
    return MappingProxyType({kind: kind in blocking for kind in HOST_COMPLETION_KINDS})


def set_executor_thread_pinned(pinned: bool) -> None:
    """Record whether the executor thread runs on cores of its own.

    One value serves the process, as the pin does: ``host_stall`` plans one
    executor-thread pin per process and device, and keeps every other thread of
    the process off its cores.

    In ``auto``, the executor's ``result`` waits then spin, as with ``0``:
    no other thread of the process may use its cores, so a sleeping wait frees
    no CPU time there. ``background`` waits run on helper threads, which a pin
    keeps off those cores, so they still sleep. The model engine sets it once
    the model is loaded, from ``host_stall``'s pin plan
    (``host_stall.will_pin_executor_thread``), before it creates any ``result``
    event: an event keeps the flags it is created with. At loop entry,
    ``host_stall.arm_executor_thread`` sets it again where its own pin does not
    happen (none is asked for, or it fails or pins nothing): to whether the
    thread runs on cores of its own anyway, pinned by the model's hooks before
    the loop (``host_stall.executor_thread_has_own_cores``). Later events and
    stream waits follow the new value; events created before then keep their
    flags. A change is logged.

    Args:
        pinned: Whether the executor thread runs, or will run, on cores of its own.
    """
    global _executor_thread_pinned
    changed = _executor_thread_pinned != bool(pinned)
    _executor_thread_pinned = bool(pinned)
    if changed and host_completion_policy()["result"]:
        logger.info(
            "Host-completion events: the executor thread runs on cores of its own, so its "
            "result waits spin"
            if _executor_thread_pinned
            else "Host-completion events: the executor thread has no cores of its own, so its "
            "result waits sleep"
        )


def host_completion_blocking(kind: HostCompletionKind) -> bool:
    """Return whether host waits of ``kind`` sleep instead of spinning.

    The selected mode decides (:func:`host_completion_policy`), except that
    ``result`` waits spin where the executor thread runs on cores of its own
    (:func:`set_executor_thread_pinned`).

    Args:
        kind: One of ``"result"``, ``"background"`` or ``"fence"``.
    """
    if kind not in HOST_COMPLETION_KINDS:
        raise ValueError(f"Unknown host-completion kind: {kind!r}")
    return host_completion_policy()[kind] and not (kind == "result" and _executor_thread_pinned)


def host_completion_event(
    kind: HostCompletionKind, *, enable_timing: bool = False, external: bool = False
) -> torch.cuda.Event:
    """Create a CUDA event that a host thread will ``synchronize()`` on.

    Args:
        kind: One of ``"result"``, ``"background"`` or ``"fence"``.
        enable_timing: Whether the event also records timing.
        external: Whether the event is recorded inside a captured CUDA graph
            (``torch.cuda.Event(external=True)``).
    """
    flags = {}
    if enable_timing:
        flags["enable_timing"] = True
    if external:
        flags["external"] = True
    if host_completion_blocking(kind):
        return torch.cuda.Event(**flags, blocking=True)
    return torch.cuda.Event(**flags)


def synchronize_stream(
    stream: torch.cuda.Stream | int, kind: HostCompletionKind, *, device: int | None = None
) -> None:
    """Wait on the host until all work queued on ``stream`` so far completes.

    When ``kind`` blocks, the wait records a blocking event at the stream's
    tail and synchronizes on it. That is the same completion point as
    ``stream.synchronize()``. Each thread reuses one event per stream, so no
    event is created per call. If the event cannot be created or recorded,
    the wait calls ``stream.synchronize()`` instead, so it never returns
    before the stream's work completes. A sync-debug run
    (``torch.cuda.set_sync_debug_mode``) also calls ``stream.synchronize()``:
    that mode checks a stream's synchronize, not an event's.

    Args:
        stream: The CUDA stream to wait for, or its raw handle.
        kind: One of ``"result"``, ``"background"`` or ``"fence"``.
        device: The device of a raw handle; the current device if omitted.
    """
    if isinstance(stream, int):
        stream = torch.cuda.ExternalStream(stream, device=device)
    # Reading the debug mode starts CUDA, and so does setting it. Before CUDA
    # starts, no mode is on: skip the read, so a wait never starts CUDA.
    if not host_completion_blocking(kind) or (
        torch.cuda.is_initialized() and torch.cuda.get_sync_debug_mode()
    ):
        stream.synchronize()
        return
    events = getattr(_tail_events, "events", None)
    if events is None:
        events = _tail_events.events = {}
    key = (stream.device_index, stream.cuda_stream)
    try:
        event = events.get(key)
        if event is None:
            event = events[key] = torch.cuda.Event(blocking=True)
        event.record(stream)
    except RuntimeError as error:
        # Callers release memory the queued work reads, such as KV pages a
        # copy is still gathering, once this returns. Without a recorded
        # event, wait on the stream itself.
        events.pop(key, None)
        logger.warning_once(
            f"Could not record a host-completion event; waiting on the stream instead: {error}",
            key="host_completion_tail_event",
        )
        stream.synchronize()
        return
    event.synchronize()
