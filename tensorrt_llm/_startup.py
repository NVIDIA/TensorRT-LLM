# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only startup timing; never adds device or distributed synchronization."""

import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator

from tensorrt_llm._startup_errors import mark_startup_stage
from tensorrt_llm._startup_events import publish_phase_completion
from tensorrt_llm.logger import logger

# A private pool may be owned by LLM rather than its proxy. Keep both
# callbacks local to initialization, never pickle them into the model args.
MULTICAST_STATUS = b"replica-multicast"
multicast_notifier: ContextVar[Callable | None] = ContextVar("multicast_notifier", default=None)
startup_owner: ContextVar[tuple[object, Callable] | None] = ContextVar(
    "startup_owner", default=None
)


def replica_ack(status: tuple) -> tuple[str, bytes]:
    """Match a worker reply to its startup phase, including errors before admission."""
    signal = status[0]
    return ("ACK", signal if isinstance(signal, bytes) else b"ERROR")


def notify_replica_proxy(queue, status: tuple) -> bool:
    """Wait for a matching acknowledgment before each startup step except END."""
    if status[0] == MULTICAST_STATUS and not status[1]:
        import zmq

        # All ranks have left the last agreement. A missing END must not
        # independently fail the leader. READY or the owner timeout settles startup.
        try:
            queue.put_nowait(status)
        except (zmq.ZMQError, OSError, RuntimeError) as exc:
            logger.warning(f"Could not report multicast completion: {exc}")
        return True
    expected = replica_ack(status)
    delivered, _ = queue.notify_with_retry_reply(status, match=lambda reply: reply == expected)
    return delivered


def notify_multicast(active: bool) -> None:
    """Rank zero arms the proxy before admission releases the other ranks."""
    notify = multicast_notifier.get()
    if notify is not None and not notify((MULTICAST_STATUS, active)):
        raise RuntimeError("Could not report replica multicast state to the proxy")


class _StartupTimer:
    """Measure one process-local interval and its non-overlapping phases.

    Nested phases are logged but excluded from the summary to avoid counting
    their time twice. Different timers/processes must not be summed together.
    """

    def __init__(self, name: str):
        """Initialize an empty timer for the named startup interval."""
        self.name = name
        self.timings: dict[str, float] = {}
        self.depth = 0
        self.started = 0.0

    def __enter__(self):
        """Start the interval and emit its start marker."""
        self.started = time.perf_counter()
        logger.info(f"[startup][pid={os.getpid()}] {self.name}: start")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Log the complete or failed interval without suppressing exceptions."""
        mark_startup_stage(exc_value, self.name)
        total = time.perf_counter() - self.started
        measured = sum(self.timings.values())
        parts = ", ".join(f"{name}={seconds:.3f}s" for name, seconds in self.timings.items())
        status = "failed" if exc_type is not None else "done"
        logger.info(
            f"[startup][pid={os.getpid()}] {self.name}: {status}, total={total:.3f}s, "
            f"unattributed={max(0.0, total - measured):.3f}s | {parts}"
        )

    def mark_initialization(self, name: str) -> None:
        """Account for the prefix before any timed phase begins."""
        elapsed = time.perf_counter() - self.started
        self.timings[name] = elapsed
        logger.info(f"[startup][pid={os.getpid()}] {self.name}/{name}: done in {elapsed:.3f}s")

    @contextmanager
    def phase(
        self,
        name: str,
        *,
        metrics: dict[str, float] | None = None,
        metric_name: str | None = None,
        completion_rank: int | None = None,
    ) -> Iterator[None]:
        """Record outermost elapsed time, including failures, and log status.

        Failed work still contributes to startup time; its exception propagates,
        records this phase as its startup stage unless an inner phase already
        did, and its completion marker is explicitly labelled ``failed``.
        When ``metrics`` is provided, accumulate the same elapsed value under
        ``metric_name`` (or ``name``), including nested phases.

        Args:
            name: Name of the phase.
            metrics: Optional metrics accumulator.
            metric_name: Override for this phase's key in the accumulator.
            completion_rank: When set, publish a successful completion for this
                rank if `TRTLLM_STARTUP_EVENT_DIR` is configured.
        """
        logger.info(f"[startup][pid={os.getpid()}] {self.name}/{name}: start")
        start = time.perf_counter()
        outermost = self.depth == 0
        self.depth += 1
        completed = False
        try:
            yield
            completed = True
        except BaseException as exc:
            mark_startup_stage(exc, f"{self.name}/{name}")
            raise
        else:
            if completion_rank is not None:
                publish_phase_completion(name, completion_rank)
        finally:
            elapsed = time.perf_counter() - start
            self.depth -= 1
            if outermost:
                self.timings[name] = self.timings.get(name, 0.0) + elapsed
            if metrics is not None:
                key = metric_name if metric_name is not None else name
                metrics[key] = metrics.get(key, 0.0) + elapsed
            status = "done" if completed else "failed"
            logger.info(
                f"[startup][pid={os.getpid()}] {self.name}/{name}: {status} in {elapsed:.3f}s"
            )
